# Catalog photo audit

![Photo review. The reference shows two 250 g packs and the incoming photo shows one 500 g pack. Both weigh the same.](evidence/cover.png)

Pairwise pre-publication QA for catalog photos with visible proof IDs. It checks that an incoming photo belongs to the expected SKU before comparing it with the approved image. Anything unreadable goes to review.

![Synthetic catalog audit showing an expected product and a mismatched incoming photo](preview.png)

[Open the offline evidence page](index.html) · [View the desktop browser capture](browser-desktop.png)

## Sealed holdout results

The first held-out pass covered 2,160 pairs across 24 new product families. It used 4,320 image files with 4,080 distinct JPEGs. The 240 byte-identical files are deliberate repeats. Training and calibration families and image hashes were disjoint from the holdout.

| Scenario | Cases | Audit outcome | Hash-only false merges |
| --- | ---: | --- | ---: |
| Recompression or renaming | 480 | 480 repeated photos found | 0 |
| New photograph of the same SKU | 240 | 240 distinct photos kept | 0 |
| Wrong size, count, family or misleading filename | 960 | 960 wrong photos flagged | 960 |
| Cropped or damaged identifier | 480 | 480 held for manual review | 240 |

The audit had zero false merges, missed duplicates or wrong variants accepted on these fixtures. The pair decisions were identical on the CPU replay. Missing and repeated outputs and an injected unsafe merge were rejected by the independent checks. [Per-scenario results](results.json)

## RTX 5090 measurement

On these same 2,160 pairs, median CPU scoring took 25.14 ms. OpenCL scoring took 3.75 ms including uploads and downloads, with 0.15 ms of profiled kernel time. These are seven measured repeats after two warmups, excluding device startup and compilation. The complete image-to-decision path took about 6.2 seconds on each backend. The CPU still decoded the files and checked the labels. OpenCL produced the same dispositions and a maximum absolute score or feature difference of 0.00000239. A separate scoring confirmation measured 27.48 ms CPU and 3.93 ms GPU with transfers, with the same parity. [Matched timing receipt](gpu-benchmark.json) · [Scoring confirmation](gpu-confirmation.json)

## Buyer summary

I can compare supplied catalog photos with approved references and flag repeated images, wrong size or pack variants, and unreadable identifiers before listing updates. This fictional test reproduces a wrong image arriving under the expected SKU filename. The output is a review CSV with one decision and its reason for each pair.

## Reproduce

Use Python 3.11 or later, Pillow and NumPy. The presentation uses locally installed Arial, Georgia Bold and Consolas. Set `CATALOG_FONT_DIR` to the directory of those Truetype fonts if the Windows Fonts directory is unavailable. The demo uses local files and never changes a catalog or deletes an image.

```powershell
python -m unittest -v test_audit
python dataset.py --out audit-run --split train
python dataset.py --out audit-run --split calibrate
python dataset.py --out audit-run --split holdout
python audit.py fit --train audit-run/train/input --train-answers audit-run/train/answers/truth.csv --calibrate audit-run/calibrate/input --calibrate-answers audit-run/calibrate/answers/truth.csv --out audit-run/model.json
python audit.py predict --input audit-run/holdout/input --model audit-run/model.json --out audit-run/predictions.csv
(Get-FileHash audit-run/predictions.csv).Hash.ToLower()
python grade.py --truth audit-run/holdout/answers/truth.csv --predictions audit-run/predictions.csv --sha256 <recorded-hash> --out audit-run/metrics.json
```

Keep holdout answers and generator source with the evaluator through the prediction freeze. Keep the training and calibration inputs separate from the held-out families. A smaller development probe is available by adding `--small` when generating each split.

The visual-only baseline uses a 64-bit difference hash and a Hamming distance limit of six. The learned comparison uses five fixed pixel-difference features, regularized logistic regression fitted on separate product families, and a duplicate threshold set from the calibration families. The workflow treats the visible proof tag as the source of product identity and demands a valid checksum before allowing a merge. Neither the filename nor a visually similar pack can override that identity.

## Scope

The photos are original illustrated packages in controlled, front-facing frames with a printed proof tag. This test covers recompression and resizing, filename changes, a second capture, near-identical size and count variants, a different product family, filename spoofing, and cropped or damaged proof labels. General OCR, arbitrary catalog search and untagged client photography remain unverified.

The optional OpenCL scorer measures the same numerical work on a locally supervised RTX 5090. Image decoding and proof-tag reading stay on the CPU. Running the GPU path requires an audited local launcher to check machine resources and verify the device context belongs to the workload.
