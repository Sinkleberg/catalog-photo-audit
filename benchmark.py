"""Matched CPU/OpenCL timings of photo feature reduction and classifier scoring."""
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from audit import DIM, decisions, features, load, logits_for
from opencl_win import Device


BLOCK = 64
KERNEL = r"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void photo_score(__global const float* input, __global const float* coeff,
                          __global float* output, int width, int first) {
    int lane = get_local_id(0);
    int row = first + get_group_id(0);
    int a = row * width * 2;
    int b = a + width;
    float av=0, sq=0, signedsum=0, coverage=0, edge=0;
    __local float reduced[5][64];
    for (int i=lane; i<width; i+=64) {
        float delta = input[a+i] - input[b+i];
        av += fabs(delta);
        sq += delta*delta;
        signedsum += delta;
        coverage += fabs(delta) > 0.08f;
        if (i >= 3) {
            float previous = input[a+i-3] - input[b+i-3];
            edge += fabs(delta-previous);
        }
    }
    reduced[0][lane]=av;
    reduced[1][lane]=sq;
    reduced[2][lane]=signedsum;
    reduced[3][lane]=coverage;
    reduced[4][lane]=edge;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride=32; stride>0; stride/=2) {
        if(lane<stride) for(int j=0;j<5;j++) reduced[j][lane]+=reduced[j][lane+stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane==0) {
        reduced[2][0]=fabs(reduced[2][0]);
        float score=coeff[5];
        for (int j=0;j<5;j++) {
            float f=reduced[j][0]/width;
            output[row*6+j]=f;
            score+=f*coeff[j];
        }
        output[row*6+5]=score;
    }
}
"""


def coefficients(model):
    weights = np.asarray(model["weights"], np.float32) / np.asarray(model["scale"], np.float32)
    offset = np.float32(model["bias"] - np.dot(np.asarray(model["mean"], np.float32), weights))
    return np.concatenate((weights, [offset])).astype(np.float32)


def cpu(data, model):
    start = time.perf_counter()
    derived = features(data)
    output = np.column_stack((derived, logits_for(derived, model)))
    return output, (time.perf_counter() - start) * 1000


class GpuScores:
    def __init__(self, device, rows, model):
        self.rows = rows
        self.weights = coefficients(model)
        self.kernel = device.compile(KERNEL, "photo_score")
        self.input = device.buffer(rows * 2 * DIM * 4)
        self.coefficient_buffer = device.buffer(self.weights.nbytes)
        self.output = device.buffer(rows * 6 * 4)

    def compute(self, data):
        if data.shape != (self.rows, 2, DIM) or data.dtype != np.float32 or not data.flags.c_contiguous:
            raise ValueError("Invalid paired feature array")
        out = np.empty((self.rows, 6), np.float32)
        before = time.perf_counter()
        self.input.write(data)
        self.coefficient_buffer.write(self.weights)
        uploaded = time.perf_counter()
        wait = sum(self.kernel((min(256, self.rows - first) * BLOCK,), (BLOCK,),
                               self.input, self.coefficient_buffer, self.output, np.int32(DIM), np.int32(first))
                   for first in range(0, self.rows, 256))
        download = time.perf_counter()
        self.output.read(out)
        finish = time.perf_counter()
        return out, {
            "upload_ms": (uploaded - before) * 1000, "profiled_kernel_ms": wait,
            "download_ms": (finish - download) * 1000, "score_with_transfers_ms": (finish - before) * 1000,
        }


def same_calls(requests, observation, left, right, model):
    first = decisions(requests, observation, left[:, 5], model)
    second = decisions(requests, observation, right[:, 5], model)
    return [(row["decision"], row["observed_sku"]) for row in first] == [(row["decision"], row["observed_sku"]) for row in second]


def run(artifact, out, *, pipeline=True):
    model = json.loads((artifact / "model.json").read_text(encoding="utf-8"))
    input_root = artifact / "holdout/input"
    requests, observed, data, decode = load(input_root)
    errors = []
    with Device() as device:
        gpu = GpuScores(device, len(data), model)
        for _ in range(2):
            cpu(data, model)
            gpu.compute(data)
        cpu_times, gpu_times = [], []
        for _ in range(7):
            reference, elapsed = cpu(data, model)
            compared, timings = gpu.compute(data)
            errors.append(float(np.max(np.abs(reference - compared))))
            if not np.allclose(reference, compared, atol=0.00012, rtol=0.00002) or not same_calls(requests, observed, reference, compared, model):
                raise ValueError("GPU score or disposition parity failed")
            cpu_times.append(elapsed)
            gpu_times.append(timings)
        complete = []
        for backend in ("cpu", "gpu", "gpu", "cpu") if pipeline else ():
            start = time.perf_counter()
            items, tags, packed, decoded_ms = load(input_root)
            result, timing = cpu(packed, model) if backend == "cpu" else gpu.compute(packed)
            finish_scores = time.perf_counter()
            calls = decisions(items, tags, result[:, 5], model)
            if [row["decision"] for row in calls] != [row["decision"] for row in decisions(requests, observed, reference[:, 5], model)]:
                raise ValueError("End-to-end disposition mismatch")
            complete.append({
                "backend": backend, "decode_ms": decoded_ms, "complete_ms": (time.perf_counter() - start) * 1000,
                "final_decisions_ms": (time.perf_counter() - finish_scores) * 1000, "scoring": timing,
            })
        result = {
            "device": device.info, "input_pairs": len(data), "input_feature_floats_per_photo": DIM,
            "warmups_per_backend": 2, "matched_scoring_repeats": 7, "cpu_score_ms": cpu_times, "gpu_score_ms": gpu_times,
            "cpu_median_ms": median(cpu_times),
            "gpu_medians_ms": {k: median(row[k] for row in gpu_times) for k in gpu_times[0]},
            "initial_decode_ms": decode, "pipeline_runs": complete,
            "maximum_absolute_error": max(errors), "decisions_equal": True, "tolerance_abs": 0.00012,
            "tolerance_relative": 0.00002,
        }
    with Path(out).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("device", "input_pairs", "cpu_median_ms", "gpu_medians_ms", "maximum_absolute_error")}))
