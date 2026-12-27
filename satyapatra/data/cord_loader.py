"""Public benchmark loader for naver-clova-ix/cord-v2 (CC-BY-4.0 / academic-commercial safe).

Builds clean + degraded + masked-field Track 3 evaluation sets from the official
CORD v2 test split (never training on test data).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from satyapatra.data.degradations import apply_region_occlusion, degrade_mobile_scan
from satyapatra.gst_utils import parse_numeric_amount


def parse_cord_idr_amount(value: Any) -> Optional[float]:
    """Parse Indonesian Rupiah amounts on CORD v2 receipts where '.' is a thousands separator.

    Examples: '13.000' -> 13000.0, '22.728' -> 22728.0, '1.250.000' -> 1250000.0, '45,000' -> 45000.0.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s.upper() in {"NULL", "NONE", "N/A", "NA", "UNREADABLE", "NOT_PRESENT", "ABSTAIN"}:
        return None
    s = re.sub(r"(?i)(rp\.?|idr|rs\.?|₹)", "", s).strip()
    # Indonesian thousands format: e.g. '13.000', '22.728', '1.250.000' (groups of 3 digits after dot)
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", s):
        return float(s.replace(".", ""))
    return parse_numeric_amount(s)


def _extract_cord_gt(ground_truth_str: str) -> Dict[str, Any]:
    """Parse CORD v2 JSON annotation into structured financial fields."""
    parsed = json.loads(ground_truth_str)
    gt_parse = parsed.get("gt_parse", {})

    total_block = gt_parse.get("total", {}) or {}
    sub_block = gt_parse.get("sub_total", {}) or {}
    menu = gt_parse.get("menu", [])
    if isinstance(menu, dict):
        menu = [menu]

    grand_total = parse_cord_idr_amount(total_block.get("total_price"))
    subtotal = parse_cord_idr_amount(sub_block.get("subtotal_price"))
    tax_amount = parse_cord_idr_amount(sub_block.get("tax_price"))
    service_charge = parse_cord_idr_amount(sub_block.get("service_price"))
    discount_amount = parse_cord_idr_amount(sub_block.get("discount_price"))
    if discount_amount is not None:
        discount_amount = abs(discount_amount)

    line_items: List[Dict[str, Any]] = []
    for item in menu:
        if not isinstance(item, dict):
            continue
        price = parse_cord_idr_amount(item.get("price"))
        cnt = parse_numeric_amount(item.get("cnt")) or 1.0
        unit = parse_cord_idr_amount(item.get("unitprice"))
        if unit is None and price is not None and cnt > 0:
            unit = round(price / cnt, 2)
        line_items.append(
            {
                "description": str(item.get("nm", "")).strip() or None,
                "quantity": cnt,
                "unit_price": unit,
                "line_total": price,
            }
        )

    return {
        "subtotal": subtotal,
        "tax_amount": tax_amount,
        "service_charge": service_charge,
        "discount_amount": discount_amount,
        "grand_total": grand_total,
        "line_items": line_items,
    }


def _find_total_bbox(ground_truth_str: str, img_size: tuple[int, int]) -> Optional[tuple[int, int, int, int]]:
    """Locate the bounding box of total.total_price from valid_line annotations for occlusion tests."""
    parsed = json.loads(ground_truth_str)
    valid_lines = parsed.get("valid_line", [])
    xs, ys = [], []
    for line in valid_lines:
        if line.get("category") == "total.total_price":
            for w in line.get("words", []):
                q = w.get("quad", {})
                for k in ("x1", "x2", "x3", "x4"):
                    if k in q:
                        xs.append(int(q[k]))
                for k in ("y1", "y2", "y3", "y4"):
                    if k in q:
                        ys.append(int(q[k]))
    if xs and ys:
        pad = 6
        return (
            max(0, min(xs) - pad),
            max(0, min(ys) - pad),
            min(img_size[0], max(xs) + pad),
            min(img_size[1], max(ys) + pad),
        )
    return None


def prepare_cord_benchmark(
    output_dir: str | Path,
    n_clean: int = 30,
    n_degraded: int = 20,
    n_occluded: int = 10,
    seed: int = 42,
    calib_ratio: float = 0.25,
) -> List[Dict[str, Any]]:
    """Download CORD v2 official test split and create clean + degraded + occluded Track 3 suite.

    Requires `datasets` package (`pip install datasets`). Only reads the official `test` split.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install Hugging Face `datasets` to load naver-clova-ix/cord-v2: pip install datasets"
        ) from exc

    out_path = Path(output_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load only the official test parquet shard (~10x faster than downloading train+val+test)
        ds = load_dataset(
            "naver-clova-ix/cord-v2",
            data_files={"test": "data/test-*.parquet"},
            split="test",
        )
    except Exception:
        ds = load_dataset("naver-clova-ix/cord-v2", split="test")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    # Filter samples that have a valid numeric grand_total
    valid_items = []
    for idx in indices:
        row = ds[idx]
        gt = _extract_cord_gt(row["ground_truth"])
        if gt["grand_total"] is not None and gt["grand_total"] > 0:
            valid_items.append((idx, row, gt))
        if len(valid_items) >= n_clean + n_degraded + n_occluded:
            break

    records: List[Dict[str, Any]] = []
    cursor = 0

    groups = [
        ("cord_clean", n_clean),
        ("cord_degraded", n_degraded),
        ("cord_occluded_total", n_occluded),
    ]

    for category, count in groups:
        for i in range(count):
            if cursor >= len(valid_items):
                break
            raw_idx, row, gt = valid_items[cursor]
            cursor += 1
            img: Image.Image = row["image"].convert("RGB")
            degs: List[str] = []
            unanswerable: List[str] = []
            gt_core = {
                "subtotal": gt["subtotal"],
                "tax_amount": gt["tax_amount"],
                "grand_total": gt["grand_total"],
            }

            if category == "cord_degraded":
                img, degs = degrade_mobile_scan(img, severity="moderate", seed=seed + cursor)
            elif category == "cord_occluded_total":
                bbox = _find_total_bbox(row["ground_truth"], img.size)
                if bbox is None:
                    # Fallback to bottom-right total band
                    w, h = img.size
                    bbox = (int(w * 0.45), int(h * 0.65), int(w * 0.96), int(h * 0.85))
                img = apply_region_occlusion(img, bbox, mode="smudge", seed=seed + cursor)
                degs.append("occlude(grand_total:smudge)")
                gt_core["grand_total"] = None
                unanswerable.append("grand_total")

            doc_id = f"{category}_{i + 1:02d}_idx{raw_idx}"
            img_path = img_dir / f"{doc_id}.png"
            img.save(img_path, format="PNG")

            n_calib = max(1, int(round(count * calib_ratio)))
            split = "calib" if i < n_calib else "test"

            records.append(
                {
                    "doc_id": doc_id,
                    "split": split,
                    "category": category,
                    "schema_type": "cord_receipt",
                    "image_path": str(img_path),
                    "rel_image_path": f"images/{doc_id}.png",
                    "ground_truth": gt_core,
                    "line_items_gt": gt["line_items"],
                    "unanswerable_fields": unanswerable,
                    "trap_fields": [],
                    "degradations": degs,
                    "source_dataset": "naver-clova-ix/cord-v2 (test split, CC-BY-4.0)",
                }
            )

    manifest_path = out_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "benchmark": "CORD-v2-Track3-Reliability",
                "license": "CC-BY-4.0 (naver-clova-ix/cord-v2 official test split; zero test leakage)",
                "seed": seed,
                "total_docs": len(records),
                "records": records,
            },
            f,
            indent=2,
        )
    return records
