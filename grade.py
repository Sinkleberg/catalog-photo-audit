"""Open an independent answer key only after a saved prediction hash is supplied."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit import LABELS, lines
from dataset import sha


def evaluate(truth, predictions):
    names = {r["case"] for r in truth}
    if len(names) != len(truth) or set(r["case"] for r in predictions) != names or len(predictions) != len(truth):
        raise ValueError("Missing, repeated, or unexpected row")
    seen = {p["case"]: p for p in predictions}
    summary, per = Counter(), defaultdict(Counter)
    for expected in truth:
        prediction = seen[expected["case"]]
        wanted, actual, baseline = expected["expected"], prediction["decision"], prediction["baseline"]
        if wanted not in LABELS or actual not in LABELS or baseline not in {"DUPLICATE", "KEEP"}:
            raise ValueError("Unexpected decision")
        bucket = per[expected["scenario"]]
        events = {
            "cases": 1, "correct": int(wanted == actual),
            "false_merges": int(actual == "DUPLICATE" and wanted != "DUPLICATE"),
            "missed_duplicates": int(wanted == "DUPLICATE" and actual != "DUPLICATE"),
            "incorrect_variant_accepted": int(wanted == "WRONG_PHOTO" and actual in {"KEEP", "DUPLICATE"}),
            "damaged_accepted": int(wanted == "REVIEW" and actual in {"KEEP", "DUPLICATE"}),
            "wrong_photos_flagged": int(wanted == actual == "WRONG_PHOTO"),
            "manual_review": int(actual == "REVIEW"),
            "unnecessary_reviews": int(actual == "REVIEW" and wanted != "REVIEW"),
            "damaged_held": int(wanted == actual == "REVIEW"),
            "baseline_false_merges": int(baseline == "DUPLICATE" and wanted != "DUPLICATE"),
            "baseline_missed_duplicates": int(baseline != "DUPLICATE" and wanted == "DUPLICATE"),
        }
        summary.update(events)
        bucket.update(events)
        summary["expected_" + wanted.lower()] += 1
        summary["observed_" + actual.lower()] += 1
    return {**dict(summary), "scenarios": {name: dict(bucket) for name, bucket in sorted(per.items())}}


def negative_controls(truth, predictions):
    before = evaluate(truth, predictions)
    nonduplicate = next(row["case"] for row in truth if row["expected"] == "WRONG_PHOTO")
    injected = [{**row, "decision": "DUPLICATE"} if row["case"] == nonduplicate else row for row in predictions]
    after = evaluate(truth, injected)
    assert after["false_merges"] > before["false_merges"]
    assert after["incorrect_variant_accepted"] > before["incorrect_variant_accepted"]
    for invalid in (predictions[1:], predictions + [predictions[-1]]):
        try:
            evaluate(truth, invalid)
        except ValueError:
            continue
        raise AssertionError("Coverage check accepted a missing or repeated row")
    return {"false_merge": True, "wrong_variant": True, "missing_record": True, "repeated_record": True}


def grade(truth_path, prediction, prediction_hash):
    if sha(prediction) != prediction_hash:
        raise ValueError("Prediction bytes do not match the saved seal")
    truth_seal = json.loads(truth_path.with_name("seal.json").read_text(encoding="utf-8"))
    if sha(truth_path) != truth_seal["truth_sha256"]:
        raise ValueError("Answer key bytes do not match the independent fixture seal")
    truth, predictions = lines(truth_path), lines(prediction)
    return {
        "prediction_sha256": prediction_hash, "truth_sha256": truth_seal["truth_sha256"],
        "image_files": truth_seal["photos"], "held_out_families": len(truth_seal["families"]),
        **evaluate(truth, predictions), "negative_controls": negative_controls(truth, predictions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = grade(args.truth, args.predictions, args.sha256)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "scenarios"}))


if __name__ == "__main__":
    main()
