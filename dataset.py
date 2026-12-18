"""Create split-isolated fictional catalogue images and authored answer manifests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

from art import company, identity, product, write_jpeg


GROUPS = {"train": range(0, 10), "calibrate": range(10, 16), "holdout": range(16, 40)}
SCENARIOS = {
    "recompressed": "DUPLICATE", "renamed": "DUPLICATE", "reshoot": "KEEP",
    "size_variant": "WRONG_PHOTO", "count_variant": "WRONG_PHOTO", "wrong_family": "WRONG_PHOTO",
    "name_spoof": "WRONG_PHOTO", "cropped_label": "REVIEW", "damaged_label": "REVIEW",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(output, split, small=False):
    dataset = output / split
    public, truth = dataset / "input", dataset / "answers"
    photos = public / "photos"
    photos.mkdir(parents=True)
    truth.mkdir()
    families = GROUPS[split][:2] if small else GROUPS[split]
    repetitions = 1 if small else 10 if split == "holdout" else 5
    rng = random.Random({"train": 5118, "calibrate": 9221, "holdout": 183700}[split])
    requests, answers = [], []
    conditions = [(family, variant % 4, scenario) for family in families
                  for variant in range(repetitions) for scenario in SCENARIOS]
    rng.shuffle(conditions)
    for family, variant, scenario in conditions:
        case = f"{rng.getrandbits(64):016x}"
        sku = identity(family, variant)
        left, right = f"{case}-a.jpg", f"{case}-b.jpg"
        if scenario == "name_spoof":
            right = f"{sku}-{case}.jpg"
        alternate_family, alternate_variant = family, variant
        if scenario == "size_variant":
            alternate_variant ^= 1
        elif scenario == "count_variant":
            alternate_variant ^= 2
        elif scenario == "name_spoof":
            alternate_variant ^= 3
        elif scenario == "wrong_family":
            alternate_family = families[(families.index(family) + min(6, len(families) - 1)) % len(families)]
        seed = rng.getrandbits(40)
        with product(family, variant, 0, seed) as original:
            write_jpeg(original, photos / left, 89)
            if scenario == "recompressed":
                write_jpeg(original, photos / right, rng.randrange(32, 62), rng.choice((0.73, 0.87, 1)))
            elif scenario == "renamed":
                shutil.copyfile(photos / left, photos / right)
            else:
                damage = "crop" if scenario == "cropped_label" else "damage" if scenario == "damaged_label" else None
                shot = rng.choice((1, 2)) if scenario == "reshoot" else 0
                with product(alternate_family, alternate_variant, shot, seed, damage) as incoming:
                    write_jpeg(incoming, photos / right, rng.randrange(54, 87))
        requests.append({"case": case, "reference": left, "incoming": right, "slot_sku": sku})
        answers.append({
            "case": case, "scenario": scenario, "family": family, "brand": company(family),
            "slot_sku": sku, "actual_sku": identity(alternate_family, alternate_variant), "expected": SCENARIOS[scenario],
        })
    write_rows(public / "requests.csv", requests)
    write_rows(truth / "truth.csv", answers)
    profile = {
        "split": split, "photos": len(requests) * 2, "cases": len(requests), "families": list(families),
        "truth_sha256": sha(truth / "truth.csv"), "requests_sha256": sha(public / "requests.csv"),
        "images": {path.name: sha(path) for path in sorted(photos.iterdir())},
    }
    (truth / "seal.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(split, len(requests), "sealed cases", profile["truth_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--split", choices=GROUPS, required=True)
    args = parser.parse_args()
    build(args.out, args.split, args.small)


if __name__ == "__main__":
    main()
