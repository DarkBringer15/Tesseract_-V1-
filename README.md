# Tesseract OCR Reading-Order Evaluation: Mini Experiment

## 1. Overview

This mini experiment evaluates the behavior of **Tesseract OCR v5.5.4** under different Page Segmentation Modes (PSMs) using a reduced subset of the perturbation manifest.

The experiment aims to investigate whether the observed OCR degradation is influenced by Tesseract's page segmentation configuration rather than solely by the applied image perturbations.

Three Page Segmentation Modes are evaluated:

- **PSM 3** — Fully automatic page segmentation, without orientation and script detection.
- **PSM 4** — Assume a single column of text of variable sizes.
- **PSM 6** — Assume a single uniform block of text.

The experiment uses the `tessdata_best` model and the LSTM OCR engine (`OEM 1`).

The evaluation includes three document datasets:

- CORD
- FUNSD
- SROIE

Two perturbation types are included:

- Block displacement
- Line compression

Each perturbation is evaluated at three different strengths.

---

## 2. Experimental Configuration

| Parameter | Value |
|---|---|
| OCR Engine | Tesseract |
| Tesseract Version | 5.5.4 |
| OCR Engine Mode | OEM 1 |
| Language | English (`eng`) |
| Model | `tessdata_best` |
| Page Segmentation Modes | PSM 3, 4, 6 |
| Datasets | CORD, FUNSD, SROIE |
| Perturbations | Block displacement, line compression |
| Strengths | 0.01, 0.02, 0.03 for block displacement; 0.02, 0.05, 0.10 for line compression |

The evaluation script also enables entity grouping:

```text
group_entities=True
y_overlap=0.5
x_gap=0.1
```

---

## 3. Generating the Mini Manifest

A reduced manifest is generated from the complete perturbation manifest.

The script selects up to three unique images per dataset while retaining all manifest rows associated with each selected image.

This approach preserves the perturbation variants belonging to the selected images, allowing clean and perturbed samples to be evaluated consistently.

### Script

```python
import csv
from collections import defaultdict

src, dst = "out_all/manifest.csv", "out_all/manifest_mini.csv"

rows = list(csv.DictReader(open(src)))

seen = defaultdict(set)
keep = []

for r in rows:
    ds = r["dataset"]

    if len(seen[ds]) < 3 or r["image_id"] in seen[ds]:
        keep.append(r)
        seen[ds].add(r["image_id"])

fnames = rows[0].keys()

with open(dst, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fnames)
    w.writeheader()
    w.writerows(keep)

per_ds = defaultdict(int)

for r in keep:
    per_ds[r["dataset"]] += 1

print(f"{dst}: {len(keep)} rows")

for ds, n in per_ds.items():
    print(f"  {ds}: {n} rows, {len(seen[ds])} unique images")
```

### Output

The resulting mini manifest contains:

- 3 unique images per dataset
- 9 unique images in total
- 54 manifest rows

The 54 rows correspond to the selected images and their associated perturbation configurations.

**Important:** This is a small pilot subset intended for debugging and configuration comparison. It is not a statistically representative sample of the complete benchmark.

---

## 4. Running the PSM Experiments

The mini manifest is evaluated using PSM 3, PSM 4, and PSM 6.

### Command

```bash
for PSM in 3 4 6; do
  echo "=== PSM $PSM ==="

  python eval_tesseract_reading_v3.py \
    --manifest out_all/manifest_mini.csv \
    --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
    --psm $PSM \
    --oem 1 \
    --out out_all/mini_psm${PSM}.csv \
    --progress-every 10 \
    --flush-every 10
done
```

### Output Files

| PSM | Output |
|---|---|
| 3 | `out_all/mini_psm3.csv` |
| 4 | `out_all/mini_psm4.csv` |
| 6 | `out_all/mini_psm6.csv` |

Each output contains the OCR evaluation results for the corresponding segmentation mode.

The experiment completed successfully for all three PSM configurations, with 54 rows written and zero skipped rows per run.

---

### 4.1 Running the PSM Sweep Script

The PSM sweep can also be executed using the `run_psm_sweep.sh` shell script.

First, make the script executable:

```bash
chmod +x run_psm_sweep.sh
```

Then execute the script with the complete manifest and output directory as arguments:

```bash
./run_psm_sweep.sh out_all/manifest.csv out_all
```

This command runs the PSM sweep using the full manifest:

- Input manifest: `out_all/manifest.csv`
- Output directory: `out_all`

The script is intended to automate the evaluation across the configured PSM values and save the corresponding results in the output directory.

**Note:** The command above uses the full manifest, unlike the mini-manifest experiment described earlier. Therefore, it should be used when conducting the full PSM evaluation rather than the reduced pilot experiment.

## 5. Evaluation Metrics

The experiment reports several metrics to evaluate OCR performance and reading-order behavior.

| Metric | Description |
|---|---|
| BaseCER | Character Error Rate on the clean image |
| ΔCER | Change in Character Error Rate after perturbation |
| BaseWER | Word Error Rate on the clean image |
| ΔWER | Change in Word Error Rate after perturbation |
| RO-ED | Reading-order edit distance |
| ΔRO | Change in reading-order edit distance |
| τ | Kendall's tau reading-order correlation |
| Δτ | Change in Kendall's tau |
| LCS | Longest Common Subsequence-based reading-order score |
| ΔLCS | Change in LCS score |
| cov | Reading-order coverage |

### Interpreting OCR Degradation

The perturbation-induced change is calculated as:

\[
\Delta CER = CER_{\text{perturbed}} - CER_{\text{clean}}
\]

Similarly:

\[
\Delta WER = WER_{\text{perturbed}} - WER_{\text{clean}}
\]

Positive values indicate increased OCR error, while negative values indicate reduced error.

A negative ΔCER or ΔWER does not necessarily mean that the perturbation improves the OCR system. It may indicate that the perturbation changes the segmentation behavior in a way that accidentally improves the recognition result.

### Reading-Order Coverage

Reading-order metrics depend on the amount of valid reading-order information available.

The evaluator flags reading-order coverage below 0.5 as unreliable.

For these cases, RO-ED, Kendall's tau, and LCS-based results should be interpreted cautiously.

---

## 6. Experimental Results

### 6.1 Baseline CER Comparison

The clean-image baseline CER differs substantially across PSM configurations.

| Dataset | PSM 3 | PSM 4 | PSM 6 |
|---|---:|---:|---:|
| CORD | 70.47% | 58.40% | 70.70% |
| FUNSD | 30.27% | 29.39% | 30.27% |
| SROIE | 39.01% | 39.01% | 35.84% |

PSM 4 produces the lowest clean-image baseline CER for CORD and FUNSD.

PSM 6 produces the lowest baseline CER for SROIE.

These differences indicate that page segmentation configuration can substantially affect OCR performance, even before perturbations are applied.

### 6.2 Block Displacement

Block displacement produces inconsistent OCR degradation across the three PSM configurations.

For example, under PSM 3:

- CORD at strength 0.03 shows a CER increase of 15.06 percentage points.
- FUNSD at strength 0.03 shows a CER increase of 5.11 percentage points.
- SROIE shows only small CER changes across the tested strengths.

Under PSM 4, CORD at strength 0.03 shows a CER increase of 4.38 percentage points.

However, under PSM 6, CORD shows negative ΔCER values across all block displacement strengths.

This suggests that the effect of block displacement depends strongly on the segmentation configuration.

### 6.3 Line Compression

Line compression also produces mixed results.

Under PSM 3:

- CORD at strength 0.10 shows a CER increase of 4.40 percentage points.
- FUNSD shows negative ΔCER values across all tested strengths.
- SROIE shows relatively small CER changes.

Under PSM 4:

- CORD at strength 0.10 shows a CER increase of 6.80 percentage points.
- FUNSD shows mixed positive and negative changes.
- SROIE remains relatively stable.

Under PSM 6:

- CORD shows substantial negative ΔWER values at strengths 0.05 and 0.10.
- FUNSD and SROIE show comparatively small changes.

The results do not demonstrate a consistent monotonic relationship between perturbation strength and OCR degradation.

---

## 7. Important Observations

### 7.1 PSM Configuration Strongly Influences OCR Results

The mini experiment demonstrates that changing the PSM configuration can significantly alter the clean-image baseline and the response to perturbations.

Therefore, perturbation robustness should not be evaluated without documenting the segmentation configuration.

### 7.2 Negative ΔCER and ΔWER Require Investigation

Several configurations produce substantial negative ΔCER values.

Examples include:

- PSM 3, CORD line compression at strength 0.02: ΔCER = -6.64%
- PSM 4, FUNSD block displacement at strength 0.02: ΔCER = -3.20%
- PSM 6, CORD block displacement at strength 0.01: ΔCER = -10.20%

These results should be investigated rather than interpreted as evidence that perturbations improve OCR robustness.

Potential explanations include:

- Small sample size
- Page segmentation instability
- Different OCR segmentation behavior on clean and perturbed images
- Accidental correction of baseline recognition errors
- Reading-order or text normalization effects

### 7.3 Reading-Order Coverage Is Limited

The evaluator reports low reading-order coverage for:

- CORD under PSM 3
- SROIE under PSM 3
- SROIE under PSM 4
- SROIE under PSM 6

These results should not be used as strong evidence of reading-order robustness.

### 7.4 Small Sample Size

The mini manifest contains only three unique images per dataset.

Although all perturbation variants for the selected images are retained, the number of independent source images remains very small.

Consequently, the results are suitable for:

- Debugging the evaluation pipeline
- Comparing PSM configurations
- Identifying suspicious baseline behavior
- Selecting configurations for a larger experiment

They are not sufficient for drawing definitive conclusions about Tesseract's robustness across the complete datasets.

---

## 8. Grouping Validation

Two grouping validation experiments are prepared.

### 8.1 Mini Manifest Validation

```bash
python eval_tesseract_reading_v3.py \
    --manifest out_all/manifest_mini.csv \
    --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
    --validate-grouping 10 \
    --out out_all/mini_grouping_validation.txt
```

This validation uses the mini manifest to inspect grouping behavior on a small set of images.

### 8.2 Full Manifest Validation

```bash
python eval_tesseract_reading_v3.py \
    --manifest out_all/manifest.csv \
    --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
    --validate-grouping 20 \
    --out out_all/grouping_validation.txt
```

This validation uses the complete manifest and a larger number of samples.

The full-manifest validation is intended to provide a more comprehensive assessment of the entity grouping procedure.

The validation outputs should be inspected before relying on reading-order metrics in the final benchmark.

---

## 9. Conclusion

The mini experiment shows that Tesseract's OCR behavior is sensitive to Page Segmentation Mode.

PSM 3, PSM 4, and PSM 6 produce different clean-image baselines and different responses to block displacement and line compression.

The observed negative ΔCER and ΔWER values, together with limited reading-order coverage and the small number of source images, indicate that the current results should be treated as preliminary.

The next step is to inspect the grouping validation outputs, investigate the unstable configurations, and repeat the evaluation using a larger subset or the complete manifest.

The mini experiment serves as a configuration and pipeline validation stage before conducting the full robustness analysis.


