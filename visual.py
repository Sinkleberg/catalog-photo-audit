"""Render the public-facing graphic from sealed synthetic batch evidence."""
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageOps

from art import font
from audit import lines


CREAM = "#f4eee3"
INK = "#26342b"
ACCENT = "#a13f29"
DARK = "#193c32"


def number(value):
    return f"{value:,}"


def pack(sku):
    variant = (int(sku) - 47000) % 4
    return f"{250 if variant % 2 == 0 else 500} g · {1 + variant // 2} pack"


def render(artifact, preview, optional_metrics):
    root = Path(artifact)
    truth = root / "holdout/answers/truth.csv"
    request_file = root / "holdout/input/requests.csv"
    stats = json.loads(Path(optional_metrics).read_text(encoding="utf-8"))
    requests = {row["case"]: row for row in lines(request_file)}
    decisions = {row["case"]: row for row in lines(root / "predictions.csv")}
    sample = next(row for row in lines(truth) if row["scenario"] == "name_spoof"
                  and decisions[row["case"]]["decision"] == "WRONG_PHOTO" and int(row["family"]) % 3 == 2)
    record = requests[sample["case"]]
    media = root / "holdout/input/photos"
    evidence = {
        "totals": {k: v for k, v in stats.items() if isinstance(v, (int, bool))},
        "scenarios": stats["scenarios"],
        "example": {
            "brand": sample["brand"], "expected": pack(sample["slot_sku"]), "incoming": pack(sample["actual_sku"]),
            "slot": sample["slot_sku"], "observed": sample["actual_sku"],
            "decision": decisions[sample["case"]]["decision"],
        },
    }
    parent = preview.parent
    shutil.copyfile(media / record["reference"], parent / "sample-expected.jpg")
    shutil.copyfile(media / record["incoming"], parent / "sample-incoming.jpg")
    with (parent / "evidence.js").open("x", encoding="utf-8") as stream:
        stream.write("window.catalogEvidence = " + json.dumps(evidence, ensure_ascii=False, indent=2) + ";\n")
    sheet = Image.new("RGB", (2800, 1600), CREAM)
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, 2800, 18), fill=DARK)
    draw.text((111, 76), "CATALOG PHOTO AUDIT", font=font(34, "mono"), fill=DARK)
    draw.text((2689, 76), "INDEPENDENT HOLDOUT / SYNTHETIC PRODUCT IMAGES", font=font(27, "mono"), fill=DARK, anchor="rt")
    draw.line((110, 145, 2690, 145), fill="#bdb5a7", width=2)
    draw.text((110, 248), "Right filename.", font=font(107, "serif"), fill=INK, anchor="lt")
    draw.text((110, 391), "Wrong product.", font=font(107, "serif"), fill=ACCENT, anchor="lt")
    draw.multiline_text((118, 599), "The incoming image used the expected SKU\nin its name. The visible proof ID pointed\nto a different size and pack count.",
                        font=font(40), fill=INK, spacing=16, anchor="la")
    draw.rounded_rectangle((112, 844, 682, 945), radius=8, fill=ACCENT)
    draw.text((146, 871), "BLOCKED FOR REPLACEMENT", font=font(33, "bold"), fill="white")
    for x, file, label, variant, sku, color in (
        (1162, record["reference"], "Expected listing photo", evidence["example"]["expected"], sample["slot_sku"], DARK),
        (1942, record["incoming"], "Incoming photo", evidence["example"]["incoming"], sample["actual_sku"], ACCENT),
    ):
        d = ImageDraw.Draw(sheet)
        d.rounded_rectangle((x - 4, 200, x + 730, 1008), radius=16, fill="#fbf7ef", outline="#c9c0ae", width=3)
        with Image.open(media / file) as image:
            image = ImageOps.fit(image, (703, 564), method=Image.Resampling.LANCZOS)
            sheet.paste(image, (x + 12, 216))
        d.rectangle((x + 12, 800, x + 717, 806), fill=color)
        d.text((x + 18, 832), label, font=font(32, "bold"), fill=color)
        d.text((x + 18, 883), variant, font=font(47, "serif"), fill=INK)
        d.text((x + 18, 947), "Proof ID " + sku, font=font(27, "mono"), fill=INK)
    draw.rectangle((0, 1082, 2800, 1488), fill=DARK)
    metrics = (
        (stats["false_merges"], "Unsafe merges", f'{number(stats["baseline_false_merges"])} with a visual hash alone'),
        (stats["expected_duplicate"] - stats["missed_duplicates"], "Repeated photos found", f'of {number(stats["expected_duplicate"])} verified repeats'),
        (stats["wrong_photos_flagged"], "Wrong listing photos flagged", f'{number(stats["manual_review"])} unreadable tags sent to review'),
    )
    for index, (value, title, subtitle) in enumerate(metrics):
        x = 112 + index * 898
        if index:
            draw.line((x - 66, 1150, x - 66, 1411), fill="#7a9688", width=2)
        draw.text((x, 1144), number(value), font=font(118, "serif"), fill="#f9f2df")
        draw.text((x, 1304), title, font=font(45, "bold"), fill="#f9f2df")
        draw.text((x, 1380), subtitle, font=font(31), fill="#c9dace")
    draw.text((113, 1524), f'{number(stats["cases"])} comparisons  /  {number(stats["image_files"])} image files  /  {stats["held_out_families"]} unseen product families',
              font=font(32, "mono"), fill=DARK)
    draw.text((2678, 1527), "FICTIONAL TAGGED PACKAGING", font=font(25, "mono"), fill=DARK, anchor="rt")
    sheet.save(preview, "PNG", compress_level=7)
