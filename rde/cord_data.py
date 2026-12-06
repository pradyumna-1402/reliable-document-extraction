"""CORD-v2 loading.

Each receipt becomes a plain dict:
    id, split, image (PIL RGB), W, H,
    words  : list[str]                 (reading order)
    boxes  : list[[x0, y0, x1, y1]]    pixel coordinates in `image`
    cats   : list[str]                 CORD field type of each word
    ent    : list[int]                 entity (CORD line / segment) id of each word
    tags   : list[str]                 BIO tag of each word
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))

# The 30 CORD field types used by LayoutLMv3 (CORD-v2 naming: "menu.sub.nm").
CORD_CATEGORIES = [
    "menu.cnt", "menu.discountprice", "menu.etc", "menu.itemsubtotal", "menu.nm",
    "menu.num", "menu.price", "menu.sub.cnt", "menu.sub.etc", "menu.sub.nm",
    "menu.sub.price", "menu.sub.unitprice", "menu.unitprice", "menu.vatyn",
    "sub_total.discount_price", "sub_total.etc", "sub_total.othersvc_price",
    "sub_total.service_price", "sub_total.subtotal_price", "sub_total.tax_price",
    "total.cashprice", "total.changeprice", "total.creditcardprice", "total.emoneyprice",
    "total.menuqty_cnt", "total.menutype_cnt", "total.total_etc", "total.total_price",
    "void_menu.nm", "void_menu.price",
]
LABEL_LIST = ["O"] + [f"{p}-{c}" for c in CORD_CATEGORIES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
NUM_LABELS = len(LABEL_LIST)  # 61

HF_SPLIT = {"train": "train", "val": "validation", "test": "test"}


def bio_from_entities(ent: list[int], cats: list[str]) -> list[str]:
    """B for the first word of each contiguous run of one entity, I for the rest."""
    tags = []
    for i, (e, c) in enumerate(zip(ent, cats)):
        if c == "O" or e < 0:
            tags.append("O")
        elif i > 0 and ent[i - 1] == e and cats[i - 1] == c:
            tags.append(f"I-{c}")
        else:
            tags.append(f"B-{c}")
    return tags


def _quad_to_box(q: dict, sx: float, sy: float) -> list[float]:
    xs = [q["x1"], q["x2"], q["x3"], q["x4"]]
    ys = [q["y1"], q["y2"], q["y3"], q["y4"]]
    return [min(xs) * sx, min(ys) * sy, max(xs) * sx, max(ys) * sy]


def parse_receipt(image, ground_truth: str, rid: str, split: str) -> dict:
    gt = json.loads(ground_truth)
    image = image.convert("RGB")
    W, H = image.size
    meta = gt.get("meta", {}).get("image_size", {})
    sx = W / meta["width"] if meta.get("width") else 1.0
    sy = H / meta["height"] if meta.get("height") else 1.0

    items = []  # (row_key, x0, word, box, cat, ent)
    for ent_id, line in enumerate(gt["valid_line"]):
        cat = line["category"]
        if cat not in CORD_CATEGORIES:
            cat = "O"
        for w in line["words"]:
            text = (w.get("text") or "").strip()
            if not text:
                continue
            box = _quad_to_box(w["quad"], sx, sy)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            items.append([w.get("row_id"), box, text, cat, ent_id, int(w.get("is_key", 0))])

    # Reading order like an OCR engine: rows top-to-bottom, words left-to-right.
    # CORD gives row ids; order rows by their mean vertical centre.
    rows: dict = {}
    for it in items:
        rows.setdefault(it[0], []).append(it)
    def row_y(r):
        return sum((b[1] + b[3]) / 2 for _, b, *_ in r) / len(r)
    ordered = []
    for r in sorted(rows.values(), key=row_y):
        ordered.extend(sorted(r, key=lambda it: it[1][0]))

    words = [it[2] for it in ordered]
    boxes = [it[1] for it in ordered]
    cats = [it[3] for it in ordered]
    ent = [it[4] for it in ordered]
    is_key = [it[5] for it in ordered]
    return dict(id=rid, split=split, image=image, W=W, H=H, words=words, boxes=boxes,
                cats=cats, ent=ent, is_key=is_key, tags=bio_from_entities(ent, cats),
                gt_parse=gt.get("gt_parse", {}))


def gold_fields(rec: dict) -> list[tuple[str, str]]:
    """Ground-truth (field type, value) pairs of a clean receipt, one per entity."""
    by_ent: dict[int, list[int]] = {}
    for i, e in enumerate(rec["ent"]):
        if rec["cats"][i] != "O":
            by_ent.setdefault(e, []).append(i)
    out = []
    for e, idx in by_ent.items():
        out.append((rec["cats"][idx[0]], " ".join(rec["words"][i] for i in idx)))
    return out


def _iter_parquet(split: str):
    """Same rows and order as datasets.load_dataset, read straight from the hub's
    parquet shards (used where the `datasets` package is not installed, e.g. on HPRC)."""
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    root = Path(snapshot_download("naver-clova-ix/cord-v2", repo_type="dataset", allow_patterns=["data/*.parquet"]))
    for f in sorted((root / "data").glob(f"{HF_SPLIT[split]}-*.parquet")):
        t = pq.read_table(f)
        for img, gt in zip(t.column("image").to_pylist(), t.column("ground_truth").to_pylist()):
            yield Image.open(io.BytesIO(img["bytes"])), gt


def iter_cord(split: str):
    """Yield receipts one at a time (each decoded image is about 3 MB, so callers
    that only need features should drop rec['image'] after use)."""
    try:
        from datasets import load_dataset
        rows = ((ex["image"], ex["ground_truth"]) for ex in
                load_dataset("naver-clova-ix/cord-v2", split=HF_SPLIT[split]))
    except ImportError:
        rows = _iter_parquet(split)
    for i, (image, gt) in enumerate(rows):
        yield parse_receipt(image, gt, f"{split}_{i:03d}", split)


def load_cord(split: str) -> list[dict]:
    return list(iter_cord(split))
