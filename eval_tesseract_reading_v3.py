#!/usr/bin/env python3
"""
Tesseract benchmark v3 — reading order evaluation with:
  * Entity->line grouping for FUNSD (auto, tunable, validatable)
  * CORD v1: RO = N/A (gt_parse is a tree, no reading order)
  * CORD v2 / SROIE: native line-level
  * Coverage warning, per-dataset aggregate, unstable-baseline flag
  * --validate-grouping N: dump N FUNSD samples for manual review

Usage (full eval):
    python eval_tesseract_reading_v3.py \
        --manifest out_all/manifest.csv \
        --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
        --psm 3 --oem 1 \
        --out out_all/reading_psm3_all.csv

Usage (validate grouping):
    python eval_tesseract_reading_v3.py \
        --manifest out_all/manifest.csv \
        --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
        --validate-grouping 20 \
        --out out_all/grouping_validation.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- edit distance
try:
    from rapidfuzz.distance import Levenshtein as _Lev

    def edit_distance(a, b):
        return _Lev.distance(a, b)
except ImportError:
    def edit_distance(a, b):
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


# ---------------------------------------------------------------- Kendall tau
try:
    from scipy.stats import kendalltau as _kendalltau

    def kendall_tau(seq_a, seq_b):
        if len(seq_a) < 2 or len(seq_b) < 2:
            return float("nan")
        tau, _ = _kendalltau(seq_a, seq_b)
        return tau
except ImportError:
    def kendall_tau(seq_a, seq_b):
        n = len(seq_a)
        if n < 2:
            return float("nan")
        c = d = 0
        for i in range(n):
            for j in range(i + 1, n):
                prod = (seq_a[i] - seq_a[j]) * (seq_b[i] - seq_b[j])
                if prod > 0:
                    c += 1
                elif prod < 0:
                    d += 1
        tot = n * (n - 1) / 2
        return (c - d) / tot if tot else float("nan")


# ---------------------------------------------------------------- LCS
def lcs_length(a, b):
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        for j in range(1, n + 1):
            cur[j] = prev[j - 1] + 1 if a[i - 1] == b[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return prev[n]


def lcs_ratio(ref_seq, hyp_seq):
    if not ref_seq:
        return 0.0
    return lcs_length(ref_seq, hyp_seq) / len(ref_seq)


# ---------------------------------------------------------------- line matching
def _line_similarity(gt: str, pred: str) -> float:
    if not gt or not pred:
        return 0.0
    lev_sim = 1.0 - edit_distance(gt, pred) / max(len(gt), len(pred))
    contain_sim = 1.0 if len(gt) >= 3 and gt in pred else 0.0
    lcs_sim = 2.0 * lcs_length(gt, pred) / (len(gt) + len(pred))
    return max(lev_sim, contain_sim, lcs_sim)


def match_lines(gt_lines, pred_lines, threshold: float = 0.35):
    cand = []
    for gi, gt in enumerate(gt_lines):
        for pi, pt in enumerate(pred_lines):
            if not pt.strip():
                continue
            sim = _line_similarity(gt, pt)
            if sim >= threshold:
                cand.append((sim, gi, pi))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_g, used_p = set(), set()
    matches = []
    for _, gi, pi in cand:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi))
    return sorted(matches)


# ---------------------------------------------------------------- RO metrics
def ro_metrics(gt_lines, pred_lines, threshold=0.35, has_reading_order=True):
    if not has_reading_order or not gt_lines:
        return {"ro_ed": None, "tau": float("nan"),
                "lcs": float("nan"), "coverage": float("nan")}
    if not pred_lines:
        return {"ro_ed": None, "tau": float("nan"), "lcs": 0.0, "coverage": 0.0}
    matches = match_lines(gt_lines, pred_lines, threshold)
    coverage = len(matches) / max(1, len(gt_lines))
    if len(matches) < 2:
        return {"ro_ed": None, "tau": float("nan"), "lcs": 0.0, "coverage": coverage}
    observed = [gi for gi, _ in sorted(matches, key=lambda t: t[1])]
    target = sorted(observed)
    return {
        "ro_ed": edit_distance(observed, target) / max(1, len(observed)),
        "tau": kendall_tau(observed, target),
        "lcs": lcs_ratio(observed, target),
        "coverage": coverage,
    }


# ---------------------------------------------------------------- text utils
def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def cer(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / max(1, len(ref))


def wer(ref: str, hyp: str) -> float:
    return edit_distance(ref.split(), hyp.split()) / max(1, len(ref.split()))


# ---------------------------------------------------------------- entity grouping
def _finalize_line(items):
    items_sorted = sorted(items, key=lambda t: t["x0"])
    return {
        "text": " ".join(t["text"] for t in items_sorted),
        "bbox": [
            min(t["x0"] for t in items_sorted),
            min(t["y0"] for t in items_sorted),
            max(t["x1"] for t in items_sorted),
            max(t["y1"] for t in items_sorted),
        ],
        "_members": [t["text"] for t in items_sorted],
    }


def group_entities_to_lines(blocks, y_overlap_thresh=0.5,
                            x_gap_frac=0.10, page_width=None):
    """
    Group entity-level blocks (e.g. FUNSD form[*]) into visual lines.
    Returns (lines, ok) where ok=False if any block lacks bbox.
    """
    if not blocks:
        return [], True
    if not all(b.get("bbox") and len(b["bbox"]) == 4 for b in blocks):
        return [{"text": b["text"], "bbox": b.get("bbox")} for b in blocks], False

    if page_width is None:
        page_width = max(b["bbox"][2] for b in blocks)

    items = []
    for b in blocks:
        x0, y0, x1, y1 = b["bbox"]
        items.append({
            "text": b["text"], "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "yc": (y0 + y1) / 2, "h": max(y1 - y0, 1),
        })

    # preserve annotation order (FUNSD form order = reading order)
    # by sorting on (yc, x0); grouping merges only spatially-close neighbors
    items.sort(key=lambda t: (t["yc"], t["x0"]))

    lines, current = [], [items[0]]
    for it in items[1:]:
        cy0 = min(t["y0"] for t in current)
        cy1 = max(t["y1"] for t in current)
        overlap = max(0, min(cy1, it["y1"]) - max(cy0, it["y0"]))
        min_h = min(min(t["h"] for t in current), it["h"])
        v_match = overlap >= y_overlap_thresh * min_h

        min_gap = min(max(0, it["x0"] - m["x1"], m["x0"] - it["x1"]) for m in current)
        h_match = min_gap <= x_gap_frac * page_width

        if v_match and h_match:
            current.append(it)
        else:
            lines.append(_finalize_line(current))
            current = [it]
    lines.append(_finalize_line(current))
    return lines, True


# ---------------------------------------------------------------- FIELDNAMES
FIELDNAMES = [
    "dataset", "split", "image_id", "perturbation", "strength",
    "gt_granularity",
    "clean_cer", "pert_cer", "d_cer",
    "clean_wer", "pert_wer", "d_wer",
    "clean_ro_ed", "pert_ro_ed", "d_ro_ed",
    "clean_kendall_tau", "pert_kendall_tau", "d_kendall_tau",
    "clean_lcs_ratio", "pert_lcs_ratio", "d_lcs_ratio",
    "clean_coverage", "pert_coverage", "d_coverage",
    "psnr", "ssim",
]


# ---------------------------------------------------------------- OCR
def tesseract_ocr_lines(img_path, tessdata_dir, psm="3", oem="1", lang="eng"):
    cmd = ["tesseract", str(img_path), "stdout",
           "--tessdata-dir", tessdata_dir,
           "-l", lang, "--oem", oem, "--psm", psm]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "tesseract failed")
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


# ---------------------------------------------------------------- GT loaders
def load_gt_blocks(json_path, group_entities=True,
                   y_overlap_thresh=0.5, x_gap_frac=0.10):
    """
    Returns dict:
      {
        "blocks": [{"text","bbox"}],   # line-level after optional grouping
        "has_reading_order": bool,
        "granularity": "line" | "entity" | "none",
        "grouping_ok": bool | None,    # None if not applicable
      }
    """

    # ---- SROIE .txt (already line-level) ----
    if json_path.suffix.lower() == ".txt":
        raw = json_path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        blocks = []
        for line in text.splitlines():
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            tr = ",".join(parts[8:]).strip()
            if not tr:
                continue
            bbox = None
            try:
                xs = [float(parts[i]) for i in (0, 2, 4, 6)]
                ys = [float(parts[i]) for i in (1, 3, 5, 7)]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
            except ValueError:
                pass
            blocks.append({"text": tr, "bbox": bbox})
        return {"blocks": blocks, "has_reading_order": True,
                "granularity": "line", "grouping_ok": None}

    with open(json_path) as f:
        data = json.load(f)

    # ---- FUNSD (entity-level; optional grouping) ----
    if isinstance(data, dict) and "form" in data:
        entities = []
        for item in data["form"]:
            t = item.get("text", "")
            if not t:
                continue
            bbox = item.get("box")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = None
            entities.append({"text": t, "bbox": bbox})

        if group_entities:
            lines, ok = group_entities_to_lines(
                entities, y_overlap_thresh=y_overlap_thresh,
                x_gap_frac=x_gap_frac,
            )
            if ok:
                return {"blocks": lines, "has_reading_order": True,
                        "granularity": "line", "grouping_ok": True}
            # fallback: entities as-is (entity-level)
            return {"blocks": entities, "has_reading_order": True,
                    "granularity": "entity", "grouping_ok": False}
        return {"blocks": entities, "has_reading_order": True,
                "granularity": "entity", "grouping_ok": None}

    # ---- CORD v2 (already line-level) ----
    if isinstance(data, dict) and "valid_line" in data:
        blocks = []
        for line in data["valid_line"]:
            texts, xs, ys = [], [], []
            for w in line.get("words", []):
                t = w.get("text", "")
                if t:
                    texts.append(t)
                q = w.get("quad")
                if isinstance(q, dict):
                    try:
                        xs.extend([q["x1"], q["x2"], q["x3"], q["x4"]])
                        ys.extend([q["y1"], q["y2"], q["y3"], q["y4"]])
                    except (KeyError, TypeError):
                        pass
            txt = " ".join(texts)
            if not txt:
                continue
            bbox = [min(xs), min(ys), max(xs), max(ys)] if xs and ys else None
            blocks.append({"text": txt, "bbox": bbox})
        return {"blocks": blocks, "has_reading_order": True,
                "granularity": "line", "grouping_ok": None}

    # ---- CORD v1: gt_parse tree — RO = N/A ----
    if isinstance(data, dict) and "gt_parse" in data:
        def flat(o):
            if isinstance(o, dict):
                return [x for v in o.values() for x in flat(v)]
            if isinstance(o, list):
                return [x for v in o for x in flat(v)]
            return [o] if isinstance(o, str) else []
        return {
            "blocks": [{"text": t, "bbox": None} for t in flat(data["gt_parse"]) if t.strip()],
            "has_reading_order": False, "granularity": "none", "grouping_ok": None,
        }

    # ---- Fallback — no reliable RO ----
    def collect(o):
        if isinstance(o, dict):
            if isinstance(o.get("text"), str):
                yield o["text"]
            for v in o.values():
                yield from collect(v)
        elif isinstance(o, list):
            for v in o:
                yield from collect(v)

    joined = "\n".join(collect(data))
    if joined.strip():
        return {
            "blocks": [{"text": ln, "bbox": None}
                       for ln in joined.splitlines() if ln.strip()],
            "has_reading_order": False, "granularity": "none", "grouping_ok": None,
        }
    raise ValueError(f"unknown GT format: {json_path}")


# ---------------------------------------------------------------- GT discovery
def find_gt(img_path, dataset):
    stem, parent = img_path.stem, img_path.parent
    root = parent.parent
    if dataset.upper() == "SROIE":
        for sub in ["box", "boxes"]:
            cand = root / sub / f"{stem}.txt"
            if cand.exists():
                return cand
    for sub in ["annotations", "anotations", "json", "jsons", "ground_truth"]:
        cand = root / sub / f"{stem}.json"
        if cand.exists():
            return cand
    return None


# ---------------------------------------------------------------- IO
def write_csv(path, rows, fieldnames=FIELDNAMES):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _isnan(x):
    try:
        return x != x
    except Exception:
        return True


def _fmt(x):
    if x is None or _isnan(x):
        return ""
    return f"{x:.4f}"


def _fmt_delta(a, b):
    if a is None or b is None or _isnan(a) or _isnan(b):
        return ""
    return f"{b - a:+.4f}"


def _mean(lst):
    return sum(lst) / len(lst) if lst else float("nan")


# ---------------------------------------------------------------- validation mode
def run_validation(args):
    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))

    # pick first N unique clean_paths from FUNSD
    seen = set()
    samples = []
    for r in rows:
        if r["dataset"].upper() != "FUNSD":
            continue
        cp = r["clean_path"]
        if cp in seen:
            continue
        seen.add(cp)
        samples.append(r)
        if len(samples) >= args.validate_grouping:
            break

    out_lines = [
        f"Grouping validation report",
        f"  manifest     : {args.manifest}",
        f"  n_samples    : {len(samples)}",
        f"  y_overlap    : {args.group_y_overlap}",
        f"  x_gap_frac   : {args.group_x_gap_frac}",
        "",
    ]

    for r in samples:
        cp = Path(r["clean_path"])
        gt_file = Path(r["gt_path"]) if r.get("gt_path") and Path(r["gt_path"]).exists() \
                  else find_gt(cp, "FUNSD")
        if gt_file is None:
            out_lines.append(f"=== {cp.name} | NO GT FOUND ===")
            continue

        with open(gt_file) as f:
            data = json.load(f)
        entities = []
        for item in data.get("form", []):
            t = item.get("text", "")
            if not t:
                continue
            bbox = item.get("box")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = None
            entities.append({"text": t, "bbox": bbox})

        grouped, ok = group_entities_to_lines(
            entities,
            y_overlap_thresh=args.group_y_overlap,
            x_gap_frac=args.group_x_gap_frac,
        )

        out_lines.append(f"=== {cp.name} | entities={len(entities)} "
                         f"grouped_lines={len(grouped)} | grouping_ok={ok} ===")
        out_lines.append("")
        out_lines.append("Entities (annotation order):")
        for i, e in enumerate(entities):
            bb = e["bbox"] if e["bbox"] else [0, 0, 0, 0]
            out_lines.append(
                f"  [{i:02d}] x={bb[0]:4.0f}-{bb[2]:4.0f} y={bb[1]:4.0f}-{bb[3]:4.0f}  {e['text']!r}"
            )
        out_lines.append("")
        out_lines.append("Grouped lines (reading order):")
        for i, g in enumerate(grouped):
            bb = g.get("bbox") or [0, 0, 0, 0]
            members = g.get("_members", [g["text"]])
            out_lines.append(
                f"  [{i:02d}] x={bb[0]:4.0f}-{bb[2]:4.0f} y={bb[1]:4.0f}-{bb[3]:4.0f}  "
                f"{g['text']!r}"
            )
            if len(members) > 1:
                out_lines.append(f"        members: {members}")
        out_lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out_lines))
    print(f"validation report written -> {args.out}")
    print(f"  inspect manually: compare entity order vs grouped lines above.")
    print(f"  if grouping merges wrong entities, tune --group-x-gap-frac "
          f"(current {args.group_x_gap_frac}) or --group-y-overlap "
          f"(current {args.group_y_overlap}).")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--tessdata", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--psm", default="3")
    ap.add_argument("--oem", default="1")
    ap.add_argument("--lang", default="eng")

    # grouping
    ap.add_argument("--no-group-entities", action="store_true",
                    help="Ablation: disable FUNSD entity->line grouping.")
    ap.add_argument("--group-y-overlap", type=float, default=0.5)
    ap.add_argument("--group-x-gap-frac", type=float, default=0.10)

    # warnings
    ap.add_argument("--min-coverage-warn", type=float, default=0.5)
    ap.add_argument("--unstable-dcer-warn", type=float, default=-2.0)

    # run mode
    ap.add_argument("--validate-grouping", type=int, default=0,
                    help="Dump N FUNSD samples as text for manual review, then exit.")
    ap.add_argument("--flush-every", type=int, default=20)
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.validate_grouping > 0:
        run_validation(args)
        return

    try:
        ver = subprocess.run(["tesseract", "--version"],
                             capture_output=True, text=True).stdout.splitlines()
        print(ver[0] if ver else "tesseract (unknown)")
    except Exception as e:
        print(f"[warn] cannot query tesseract version: {e}")
    print(f"oem={args.oem} psm={args.psm} lang={args.lang} "
          f"tessdata={args.tessdata}")
    print(f"group_entities={not args.no_group_entities} "
          f"(y_overlap={args.group_y_overlap}, x_gap={args.group_x_gap_frac})")

    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        write_csv(args.out, [])
        return
    if args.limit > 0:
        rows = rows[:args.limit]
        print(f"[--limit] {len(rows)} rows")

    # --- grid completeness check ---
    per_image = defaultdict(set)
    for r in rows:
        per_image[(r["dataset"], r["split"], r["image_id"])].add(
            (r["perturbation"], r["strength"])
        )
    expected = {
        ("block_displacement", "0.01"), ("block_displacement", "0.02"),
        ("block_displacement", "0.03"),
        ("line_compression", "0.02"), ("line_compression", "0.05"),
        ("line_compression", "0.10"),
    }
    complete = sum(1 for v in per_image.values() if expected.issubset(v))
    print(f"images: {len(per_image)} | complete grid: {complete}/{len(per_image)}")

    clean_cache = {}
    out_rows = []
    skipped = defaultdict(int)
    total_skipped = 0

    def flush():
        write_csv(args.out, out_rows)

    for idx, row in enumerate(rows, 1):
        ds = row["dataset"]; iid = row["image_id"]
        pert = row["perturbation"]; st = row["strength"]
        clean_path = Path(row["clean_path"])
        pert_path = Path(row["perturbed_path"])
        key = str(clean_path)

        # ---------- clean pass ----------
        if key not in clean_cache:
            gt_file = None
            if row.get("gt_path") and Path(row["gt_path"]).exists():
                gt_file = Path(row["gt_path"])
            if gt_file is None:
                gt_file = find_gt(clean_path, ds)

            if gt_file is None:
                print(f"[warn] no GT for {clean_path}")
                clean_cache[key] = None
            else:
                try:
                    gt = load_gt_blocks(
                        gt_file,
                        group_entities=not args.no_group_entities,
                        y_overlap_thresh=args.group_y_overlap,
                        x_gap_frac=args.group_x_gap_frac,
                    )
                    gt_lines = [_ws(b["text"]) for b in gt["blocks"]]
                    gt_lines = [l for l in gt_lines if l]
                    gt_str = "\n".join(gt_lines)

                    clean_lines = [_ws(l) for l in tesseract_ocr_lines(
                        clean_path, args.tessdata, args.psm, args.oem, args.lang)]
                    clean_str = " ".join(clean_lines)

                    c_cer = cer(_ws(gt_str), _ws(clean_str))
                    c_wer = wer(_ws(gt_str), _ws(clean_str))
                    c_ro = ro_metrics(gt_lines, clean_lines,
                                      has_reading_order=gt["has_reading_order"])

                    clean_cache[key] = {
                        "gt_str": gt_str, "gt_lines": gt_lines,
                        "has_ro": gt["has_reading_order"],
                        "granularity": gt["granularity"],
                        "grouping_ok": gt["grouping_ok"],
                        "cer": c_cer, "wer": c_wer, "ro": c_ro,
                    }
                except Exception as e:
                    print(f"[warn] clean failed for {clean_path}: {e}")
                    clean_cache[key] = None

        if clean_cache.get(key) is None:
            skipped[(ds, pert, st)] += 1
            total_skipped += 1
            continue

        c = clean_cache[key]

        # ---------- perturbed pass ----------
        try:
            pert_lines = [_ws(l) for l in tesseract_ocr_lines(
                pert_path, args.tessdata, args.psm, args.oem, args.lang)]
            pert_str = " ".join(pert_lines)
            p_cer = cer(_ws(c["gt_str"]), _ws(pert_str))
            p_wer = wer(_ws(c["gt_str"]), _ws(pert_str))
            p_ro = ro_metrics(c["gt_lines"], pert_lines,
                              has_reading_order=c["has_ro"])
        except Exception as e:
            print(f"[warn] pert failed for {pert_path}: {e}")
            skipped[(ds, pert, st)] += 1
            total_skipped += 1
            continue

        out_rows.append({
            "dataset": ds, "split": row["split"], "image_id": iid,
            "perturbation": pert, "strength": st,
            "gt_granularity": c["granularity"],
            "clean_cer": f"{c['cer']:.4f}",
            "pert_cer": f"{p_cer:.4f}",
            "d_cer": f"{p_cer - c['cer']:+.4f}",
            "clean_wer": f"{c['wer']:.4f}",
            "pert_wer": f"{p_wer:.4f}",
            "d_wer": f"{p_wer - c['wer']:+.4f}",
            "clean_ro_ed": _fmt(c["ro"]["ro_ed"]),
            "pert_ro_ed": _fmt(p_ro["ro_ed"]),
            "d_ro_ed": _fmt_delta(c["ro"]["ro_ed"], p_ro["ro_ed"]),
            "clean_kendall_tau": _fmt(c["ro"]["tau"]),
            "pert_kendall_tau": _fmt(p_ro["tau"]),
            "d_kendall_tau": _fmt_delta(c["ro"]["tau"], p_ro["tau"]),
            "clean_lcs_ratio": _fmt(c["ro"]["lcs"]),
            "pert_lcs_ratio": _fmt(p_ro["lcs"]),
            "d_lcs_ratio": _fmt_delta(c["ro"]["lcs"], p_ro["lcs"]),
            "clean_coverage": _fmt(c["ro"]["coverage"]),
            "pert_coverage": _fmt(p_ro["coverage"]),
            "d_coverage": _fmt_delta(c["ro"]["coverage"], p_ro["coverage"]),
            "psnr": row.get("psnr", ""), "ssim": row.get("ssim", ""),
        })

        if args.flush_every and len(out_rows) % args.flush_every == 0:
            flush()
        if args.progress_every and idx % args.progress_every == 0:
            print(f"  [{idx}/{len(rows)}] kept={len(out_rows)} skipped={total_skipped}")

    flush()
    print(f"\nwrote {len(out_rows)} rows -> {args.out} (skipped {total_skipped})")
    if not out_rows:
        return

    # ---------- aggregate ----------
    agg = defaultdict(lambda: {
        "clean_cer": [], "d_cer": [], "clean_wer": [], "d_wer": [],
        "clean_ro": [], "d_ro": [], "clean_tau": [], "d_tau": [],
        "clean_lcs": [], "d_lcs": [], "clean_cov": [], "d_cov": [],
        "granularity": set(), "has_ro_any": False,
    })
    for r in out_rows:
        k = (r["dataset"], r["perturbation"], r["strength"])
        agg[k]["clean_cer"].append(float(r["clean_cer"]))
        agg[k]["d_cer"].append(float(r["d_cer"]))
        agg[k]["clean_wer"].append(float(r["clean_wer"]))
        agg[k]["d_wer"].append(float(r["d_wer"]))
        agg[k]["granularity"].add(r["gt_granularity"])
        if r["clean_ro_ed"]:
            agg[k]["clean_ro"].append(float(r["clean_ro_ed"]))
            agg[k]["has_ro_any"] = True
        if r["d_ro_ed"]:
            agg[k]["d_ro"].append(float(r["d_ro_ed"]))
        if r["clean_kendall_tau"]:
            agg[k]["clean_tau"].append(float(r["clean_kendall_tau"]))
        if r["d_kendall_tau"]:
            agg[k]["d_tau"].append(float(r["d_kendall_tau"]))
        if r["clean_lcs_ratio"]:
            agg[k]["clean_lcs"].append(float(r["clean_lcs_ratio"]))
        if r["d_lcs_ratio"]:
            agg[k]["d_lcs"].append(float(r["d_lcs_ratio"]))
        if r["clean_coverage"]:
            agg[k]["clean_cov"].append(float(r["clean_coverage"]))
        if r["d_coverage"]:
            agg[k]["d_cov"].append(float(r["d_coverage"]))

    print(
        f"\n{'ds':6} {'perturb':19} {'str':>5} {'gr':6} {'n':>4} "
        f"{'BaseCER':>8} {'ΔCER':>8} {'BaseWER':>8} {'ΔWER':>8} "
        f"{'RO-ED':>7} {'ΔRO':>7} {'τ':>7} {'Δτ':>7} "
        f"{'LCS':>7} {'ΔLCS':>7} {'cov':>6}"
    )
    warn_coverage = []
    warn_unstable = []
    for (ds, pert, st), v in sorted(agg.items()):
        n = len(v["d_cer"])
        if n == 0:
            continue
        gr = ",".join(sorted(v["granularity"]))[:6]
        mean_bc = _mean(v["clean_cer"]) * 100
        mean_dc = _mean(v["d_cer"]) * 100
        mean_bw = _mean(v["clean_wer"]) * 100
        mean_dw = _mean(v["d_wer"]) * 100
        mean_ro = _mean(v["clean_ro"])
        mean_dro = _mean(v["d_ro"])
        mean_tau = _mean(v["clean_tau"])
        mean_dtau = _mean(v["d_tau"])
        mean_lcs = _mean(v["clean_lcs"])
        mean_dlcs = _mean(v["d_lcs"])
        mean_cov = _mean(v["clean_cov"])

        def f(x, fmt):
            return "   N/A " if _isnan(x) else format(x, fmt)

        print(
            f"{ds:6} {pert:19} {st:>5} {gr:6} {n:>4} "
            f"{mean_bc:7.2f}% {mean_dc:+7.2f}% "
            f"{mean_bw:7.2f}% {mean_dw:+7.2f}% "
            f"{f(mean_ro, '7.3f')} {f(mean_dro, '+7.3f')} "
            f"{f(mean_tau, '7.3f')} {f(mean_dtau, '+7.3f')} "
            f"{f(mean_lcs, '7.3f')} {f(mean_dlcs, '+7.3f')} "
            f"{f(mean_cov, '6.2f')}"
        )
        if v["has_ro_any"] and not _isnan(mean_cov) and mean_cov < args.min_coverage_warn:
            warn_coverage.append((ds, pert, st, mean_cov))
        if not _isnan(mean_dc) and mean_dc < args.unstable_dcer_warn:
            warn_unstable.append((ds, pert, st, mean_dc))

    print()
    if warn_coverage:
        print(f"[!] low RO coverage (< {args.min_coverage_warn}): "
              f"RO metrics unreliable for these cells:")
        for ds, pert, st, cov in warn_coverage:
            print(f"    {ds:6} {pert:19} {st:>5}  cov={cov:.2f}")
    if warn_unstable:
        print(f"[!] unstable baseline (ΔCER < {args.unstable_dcer_warn}%): "
              f"perturbation should not improve OCR — likely PSM instability "
              f"or small n:")
        for ds, pert, st, d in warn_unstable:
            print(f"    {ds:6} {pert:19} {st:>5}  ΔCER={d:+.2f}%")
    if not warn_coverage and not warn_unstable:
        print("[ok] no coverage or unstable-baseline warnings.")


if __name__ == "__main__":
    main()