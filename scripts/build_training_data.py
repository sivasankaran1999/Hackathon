#!/usr/bin/env python3
"""
Build training JSONL from raw datasets (folder-per-class or CSV).

Each line: {"image_path": "/path/to/image.jpg", "prompt": "...", "response": "..."}
The response is synthetic (observation + diagnosis) from the label.

Usage:
  # Folder-per-class: data/raw/surface_crack/Positive/*.jpg, Negative/*.jpg
  python scripts/build_training_data.py --root data/raw/surface_crack --out data/train/surface_crack.jsonl

  # CSV with columns: path, label (path can be relative to --root)
  python scripts/build_training_data.py --root data/raw --csv data/manifest.csv --out data/train/train.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

# Default prompt the model will see during training
DEFAULT_PROMPT = (
    "You are a building diagnostic assistant for field technicians. "
    "Look at this image of a building or structure. Describe what you see and give a brief diagnosis: "
    "issue type, severity (Low/Medium/High/Critical), and recommended actions. Be concise."
)

# Templates: label -> list of possible response snippets (one will be chosen at random for variety)
RESPONSE_TEMPLATES = {
    "crack": [
        "I see visible cracking on the surface. This may indicate structural stress or settling. "
        "Diagnosis: **Issue type:** Crack. **Severity:** Medium. **Summary:** Surface crack observed. "
        "**Recommended actions:** Monitor for widening; consider structural assessment if crack grows or is near load-bearing elements."
    ],
    "no_crack": [
        "I see no significant cracking in this image. The surface appears normal for age and use. "
        "Diagnosis: **Issue type:** None observed. **Severity:** N/A. **Summary:** No defect identified. "
        "**Recommended actions:** No immediate action required; continue routine inspection."
    ],
    "positive": [
        "I see visible cracking on the surface. This may indicate structural stress or settling. "
        "Diagnosis: **Issue type:** Crack. **Severity:** Medium. **Summary:** Surface crack observed. "
        "**Recommended actions:** Monitor for widening; consider structural assessment if crack grows."
    ],
    "negative": [
        "I see no significant cracking in this image. The surface appears normal. "
        "Diagnosis: **Issue type:** None observed. **Severity:** N/A. **Summary:** No defect identified. "
        "**Recommended actions:** No immediate action required."
    ],
    "water_seepage": [
        "I see signs of water seepage or moisture on the surface. "
        "Diagnosis: **Issue type:** Water seepage. **Severity:** Medium. **Summary:** Moisture/water staining observed. "
        "**Recommended actions:** Locate source (pipe, condensation, ingress); repair and dry affected area."
    ],
    "water_damage": [
        "I see water damage or staining. "
        "Diagnosis: **Issue type:** Water damage. **Severity:** Medium–High. **Summary:** Water-related damage observed. "
        "**Recommended actions:** Identify and fix source; assess for mold; repair and dry."
    ],
    "mold": [
        "I see visible mold or fungal growth. "
        "Diagnosis: **Issue type:** Mold. **Severity:** High. **Summary:** Mold growth observed. "
        "**Recommended actions:** Address moisture source; remediate mold; improve ventilation."
    ],
    "peeling_paint": [
        "I see peeling or failing paint. "
        "Diagnosis: **Issue type:** Peeling paint. **Severity:** Low–Medium. **Summary:** Paint adhesion failure. "
        "**Recommended actions:** Prepare surface; repaint; address moisture if present."
    ],
    "rust": [
        "I see rust or corrosion. "
        "Diagnosis: **Issue type:** Rust/Corrosion. **Severity:** Medium. **Summary:** Corrosion observed. "
        "**Recommended actions:** Remove rust; treat and protect surface; replace if structural."
    ],
    "plumbing": [
        "I see pipe or plumbing-related defect. "
        "Diagnosis: **Issue type:** Plumbing defect. **Severity:** Medium. **Summary:** Pipe/plumbing issue observed. "
        "**Recommended actions:** Inspect pipe run; repair or replace as needed."
    ],
    "electrical": [
        "I see signs of electrical fault or burn/damage. "
        "Diagnosis: **Issue type:** Electrical fault. **Severity:** High–Critical. **Summary:** Electrical damage observed. "
        "**Recommended actions:** Isolate circuit; have qualified electrician inspect and repair."
    ],
    "normal": [
        "I see no significant defects. The area appears in normal condition. "
        "Diagnosis: **Issue type:** None. **Severity:** N/A. **Summary:** No defect identified. "
        "**Recommended actions:** No immediate action required."
    ],
}


def _normalize_label(name: str) -> str:
    n = name.strip().lower().replace(" ", "_").replace("-", "_")
    if n in ("positive", "pos", "crack", "cracks"):
        return "positive"
    if n in ("negative", "neg", "no_crack", "normal"):
        return "negative"
    if n in ("water_seepage", "water", "seepage"):
        return "water_seepage"
    if n in ("mold", "mould"):
        return "mold"
    if n in ("peeling", "peeling_paint", "paint"):
        return "peeling_paint"
    if n in ("rust", "corrosion", "pipe", "pipeline", "plumbing"):
        return "rust" if "rust" in n or "corrosion" in n else "plumbing"
    if n in ("electrical", "fault", "burn"):
        return "electrical"
    return n


def _get_response(label: str) -> str:
    templates = RESPONSE_TEMPLATES.get(label, RESPONSE_TEMPLATES.get("normal", ["No defect observed."]))
    if isinstance(templates, list):
        return random.choice(templates)
    return templates


def collect_from_folders(root: Path) -> list[tuple[Path, str]]:
    """Scan root for class folders; each subdir name = label. Returns [(abs_path, label), ...]."""
    pairs = []
    root = root.resolve()
    if not root.is_dir():
        return pairs
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        label = _normalize_label(class_dir.name)
        for f in class_dir.iterdir():
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                pairs.append((f, label))
    return pairs


def collect_from_csv(csv_path: Path, root: Path) -> list[tuple[Path, str]]:
    """CSV with header; columns must include path and label (or class). Returns [(abs_path, label), ...]."""
    pairs = []
    root = root.resolve()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            path_str = row.get("path") or row.get("image_path") or row.get("image") or row.get("file")
            label_str = row.get("label") or row.get("class") or row.get("category") or "normal"
            if not path_str:
                continue
            path = (root / path_str.strip()).resolve()
            if not path.exists():
                continue
            label = _normalize_label(label_str)
            pairs.append((path, label))
    return pairs


def main():
    ap = argparse.ArgumentParser(description="Build training JSONL from raw images + labels.")
    ap.add_argument("--root", type=Path, default=Path("data/raw"), help="Root dir for images or CSV paths")
    ap.add_argument("--csv", type=Path, default=None, help="If set, read paths and labels from CSV (columns: path, label)")
    ap.add_argument("--out", type=Path, default=Path("data/train/train.jsonl"), help="Output JSONL path")
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt text for all examples")
    ap.add_argument("--max", type=int, default=0, help="Max examples per label (0 = no limit)")
    args = ap.parse_args()

    if args.csv and args.csv.exists():
        pairs = collect_from_csv(args.csv, args.root)
    else:
        pairs = collect_from_folders(args.root)

    if not pairs:
        print("No images found. Use --root and either folder-per-class or --csv.")
        return 1

    # Optional: cap per label for balance
    if args.max > 0:
        by_label: dict[str, list] = {}
        for path, label in pairs:
            by_label.setdefault(label, []).append((path, label))
        pairs = []
        for label, group in by_label.items():
            random.shuffle(group)
            pairs.extend(group[: args.max])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for path, label in pairs:
            response = _get_response(label)
            obj = {"image_path": str(path), "prompt": args.prompt, "response": response}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pairs)} examples to {args.out}")
    return 0


if __name__ == "__main__":
    exit(main())
