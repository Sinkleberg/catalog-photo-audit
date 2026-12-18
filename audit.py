"""Read catalog inputs and produce image QA decisions without access to holdout answers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from art import CELL, SIZE, TAG


WIDTH, CHANNELS = 32, 3
DIM = WIDTH * WIDTH * CHANNELS
LABELS = ("DUPLICATE", "KEEP", "WRONG_PHOTO", "REVIEW")


def lines(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_tag(image):
    if abs(image.width / image.height - SIZE[0] / SIZE[1]) > 0.017:
        return None
    normal = np.asarray(image.resize(SIZE, Image.Resampling.LANCZOS).convert("L"))
    x, y = TAG
    field = np.empty((6, 10), dtype=np.uint8)
    for row in range(6):
        ys = y + row * CELL + 3
        for col in range(10):
            xs = x + col * CELL + 3
            field[row, col] = np.median(normal[ys:ys + 4, xs:xs + 4]) < 117
    if not (field[0].all() and field[:, 0].all() and np.array_equal(field[:, -1], [1, 1, 0, 1, 0, 1])
            and np.array_equal(field[-1, 1:-1], [1, 0, 1, 0, 1, 0, 1, 0])):
        return None
    packet = np.packbits(field[1:-1, 1:-1]).tobytes()
    if hashlib.blake2s(packet[:2], digest_size=2, person=b"pack-v1").digest() != packet[2:]:
        return None
    return int.from_bytes(packet[:2], "big")


def asset(path):
    with Image.open(path) as source:
        source = source.convert("RGB")
        tag = read_tag(source)
        base = source.resize(SIZE, Image.Resampling.LANCZOS).crop((26, 16, 455, 273))
        pixels = np.asarray(base.resize((WIDTH, WIDTH), Image.Resampling.BILINEAR), dtype=np.float32).reshape(DIM) / np.float32(255)
        mono = np.asarray(base.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
        return tag, pixels, mono[:, 1:] > mono[:, :-1]


def load(input_root):
    start = time.perf_counter()
    requests = lines(input_root / "requests.csv")
    if not requests:
        raise ValueError("Empty request manifest")
    packed = np.empty((len(requests), 2, DIM), np.float32)
    names = set()
    observations = []
    pictures = input_root / "photos"
    for row_number, row in enumerate(requests):
        if row["case"] in names:
            raise ValueError("Repeated request ID")
        names.add(row["case"])
        if any(Path(row[field]).name != row[field] or Path(row[field]).suffix.lower() != ".jpg" for field in ("reference", "incoming")):
            raise ValueError("Expected direct JPG filenames")
        first, left, a = asset(pictures / row["reference"])
        second, right, b = asset(pictures / row["incoming"])
        packed[row_number, 0] = left
        packed[row_number, 1] = right
        observations.append((first, second, int(np.count_nonzero(a != b))))
    return requests, observations, packed, (time.perf_counter() - start) * 1000


def features(packed):
    output = np.empty((len(packed), 5), np.float32)
    for start in range(0, len(packed), 128):
        paired = packed[start:start + 128]
        delta = paired[:, 0] - paired[:, 1]
        absolute = np.abs(delta)
        output[start:start + len(paired)] = np.column_stack((
            np.mean(absolute, axis=1),
            np.mean(delta * delta, axis=1),
            np.abs(np.mean(delta, axis=1)),
            np.mean(absolute > np.float32(0.08), axis=1, dtype=np.float32),
            np.sum(np.abs(delta[:, CHANNELS:] - delta[:, :-CHANNELS]), axis=1) / np.float32(DIM),
        ))
    return output


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))


def sample(input_root, answers):
    requests, observed, arrays, _ = load(input_root)
    truth = {row["case"]: row for row in lines(answers)}
    if set(truth) != {row["case"] for row in requests}:
        raise ValueError("Training answers do not match requests")
    usable = [i for i, (a, b, _) in enumerate(observed)
              if a is not None and a == b == int(requests[i]["slot_sku"])]
    return features(arrays[usable]), np.asarray([truth[requests[i]["case"]]["expected"] == "DUPLICATE" for i in usable])


def fit(training, training_answers, calibration, calibration_answers):
    x, y = sample(training, training_answers)
    cx, cy = sample(calibration, calibration_answers)
    if min(np.count_nonzero(y), np.count_nonzero(~y), np.count_nonzero(cy), np.count_nonzero(~cy)) < 2:
        raise ValueError("Both photo classes need separate training and calibration evidence")
    mean = x.mean(axis=0, dtype=np.float64)
    scale = np.maximum(x.std(axis=0, dtype=np.float64), 0.0000001)
    x = (x - mean) / scale
    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(700):
        error = sigmoid(x @ weights + bias) - y
        weights -= 0.08 * ((x.T @ error) / len(x) + 0.003 * weights)
        bias -= 0.08 * float(error.mean())
    logits = ((cx - mean) / scale) @ weights + bias
    highest_other = float(np.max(logits[~cy]))
    lowest_repeat = float(np.min(logits[cy]))
    cutoff = (highest_other + lowest_repeat) / 2 if highest_other < lowest_repeat else highest_other + 0.0001
    return {
        "weights": weights.tolist(), "mean": mean.tolist(), "scale": scale.tolist(), "bias": bias, "cutoff_logit": cutoff,
        "training_pairs": len(y), "training_repeats": int(y.sum()), "calibration_pairs": len(cy),
        "calibration_repeats": int(cy.sum()), "calibration_highest_reshoot": highest_other,
        "calibration_lowest_repeat": lowest_repeat, "calibration_incorrect_merges": int(np.sum((logits >= cutoff) & ~cy)),
        "calibration_missed_repeats": int(np.sum((logits < cutoff) & cy)),
    }


def logits_for(x, model):
    weights = np.asarray(model["weights"], np.float32) / np.asarray(model["scale"], np.float32)
    bias = np.float32(model["bias"] - np.dot(np.asarray(model["mean"], np.float32), weights))
    return x @ weights + bias


def decisions(requests, observation, logits, model):
    rows = []
    for req, (reference, incoming, hamming), score in zip(requests, observation, logits):
        slot = int(req["slot_sku"])
        if reference is None or reference != slot:
            answer, reason = "REVIEW", "reference ID missing or inconsistent"
        elif incoming is None:
            answer, reason = "REVIEW", "proof ID missing or unreadable"
        elif incoming != slot:
            answer, reason = "WRONG_PHOTO", "observed proof ID differs from assigned SKU"
        elif score >= model["cutoff_logit"]:
            answer, reason = "DUPLICATE", "same proof ID and matching photo features"
        else:
            answer, reason = "KEEP", "same proof ID and a distinct capture"
        rows.append({
            "case": req["case"], "decision": answer, "reason": reason,
            "slot_sku": slot, "observed_sku": incoming if incoming is not None else "",
            "photo_logit": round(float(score), 6), "baseline": "DUPLICATE" if hamming <= 6 else "KEEP",
            "baseline_hamming": hamming,
        })
    return rows


def predict(input_root, model):
    requests, observations, data, read_ms = load(input_root)
    start = time.perf_counter()
    scores = logits_for(features(data), model)
    score_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    rows = decisions(requests, observations, scores, model)
    return rows, {"decode_features_ms": read_ms, "cpu_scoring_ms": score_ms,
                  "decisions_ms": (time.perf_counter() - start) * 1000}


def save_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="mode", required=True)
    train = tasks.add_parser("fit")
    for name in ("train", "train-answers", "calibrate", "calibrate-answers", "out"):
        train.add_argument("--" + name, required=True, type=Path)
    read = tasks.add_parser("predict")
    for name in ("input", "model", "out"):
        read.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    if args.mode == "fit":
        model = fit(args.train, args.train_answers, args.calibrate, args.calibrate_answers)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(model, out, indent=2)
            out.write("\n")
    else:
        model = json.loads(args.model.read_text(encoding="utf-8"))
        rows, timing = predict(args.input, model)
        save_rows(args.out, rows)
        print(json.dumps({"cases": len(rows), **timing}))


if __name__ == "__main__":
    main()
