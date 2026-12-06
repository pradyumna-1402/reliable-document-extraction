"""Build the Corrupted-CORD benchmark.

    python prepare_data.py            # everything (Track B OCR takes a few minutes)

Outputs (under data/):
    trackB/{split}_{level}.json   real-OCR receipts aligned to CORD labels
    trackB/images/*.jpg           the degraded photos the OCR saw
    trackB/audit.json             alignment audit (scope, match rate, recall, text accuracy)
    trackB/audit_*.png            overlays for a manual check of the alignment
    conf_model.json               empirical OCR-confidence pools (train split only)
    trackA/{split}.json           frozen Track A suites for val and test
"""
from __future__ import annotations

import json
import random
from multiprocessing import Pool
from pathlib import Path

from rde.cord_data import PROJECT_ROOT, load_cord
from rde.confidence import ConfidenceModel
from rde.corruptions import ERROR_TYPES, SEVERITIES, corrupt
from rde.track_b import DEGRADATIONS, build_track_b_receipt

DATA = PROJECT_ROOT / "data"
TB = DATA / "trackB"
TA = DATA / "trackA"

# Which degradation levels to OCR per split. Train OCR is only used for the
# confidence pools (never for training labels), val for tuning, test for results.
TRACK_B_PLAN = {
    "train": ["clean", "medium"],
    "val": ["clean", "low", "medium", "high"],
    "test": ["clean", "low", "medium", "high"],
}
LEVEL_SEED = {"clean": 0, "low": 1, "medium": 2, "high": 3}

_REFS: dict = {}


def _init(split):
    global _REFS
    _REFS = {r["id"]: r for r in load_cord(split)}


def _work(args):
    rid, level = args
    ref = _REFS[rid]
    seed = int(rid.split("_")[1]) * 10 + LEVEL_SEED[level]
    rec, img, stats = build_track_b_receipt(ref, level, seed)
    img_path = TB / "images" / f"{rec['id']}.jpg"
    img.save(img_path, quality=95)
    rec["image_path"] = str(img_path.relative_to(PROJECT_ROOT))
    return rec, stats


def build_track_b():
    (TB / "images").mkdir(parents=True, exist_ok=True)
    audit = {}
    for split, levels in TRACK_B_PLAN.items():
        ids = [r["id"] for r in load_cord(split)]
        for level in levels:
            out = TB / f"{split}_{level}.json"
            if out.exists():
                print("exists", out)
                audit[f"{split}_{level}"] = json.loads(out.read_text())["audit"]
                continue
            with Pool(8, initializer=_init, initargs=(split,)) as pool:
                results = pool.map(_work, [(i, level) for i in ids], chunksize=4)
            recs = [r for r, _ in results]
            agg: dict = {}
            for _, st in results:
                for k, v in st.items():
                    agg[k] = agg.get(k, 0) + v
            a = dict(
                receipts=len(recs),
                ocr_words=agg["n_ocr"],
                in_scope_frac=agg["n_in_scope"] / max(1, agg["n_ocr"]),
                matched_frac_of_in_scope=agg["n_matched"] / max(1, agg["n_in_scope"]),
                reference_word_recall=agg["n_ref_recalled"] / max(1, agg["n_ref"]),
                exact_text_of_matched=agg["n_exact_text"] / max(1, agg["n_matched"]),
                reference_words_read_exactly=agg["n_exact_text"] / max(1, agg["n_ref"]),
                degradation=DEGRADATIONS[level],
            )
            audit[f"{split}_{level}"] = a
            out.write_text(json.dumps({"audit": a, "records": recs}))
            print(split, level, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items() if k != "degradation"})
    (TB / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def audit_overlays(n=4):
    """Draw OCR boxes coloured by aligned label next to the reference boxes."""
    from PIL import Image, ImageDraw
    from rde.track_b import rotate_box
    refs = {r["id"]: r for r in load_cord("test")}
    for level in ("clean", "medium"):
        recs = json.loads((TB / f"test_{level}.json").read_text())["records"][:n]
        for rec in recs:
            ref = refs[rec["ref_id"]]
            img = Image.open(PROJECT_ROOT / rec["image_path"]).convert("RGB")
            d = ImageDraw.Draw(img)
            for b in ref["boxes"]:
                d.rectangle(rotate_box(b, rec["angle"], ref["W"], ref["H"]), outline=(0, 160, 0), width=1)
            for w, b, t, ok in zip(rec["words"], rec["boxes"], rec["tags"], rec["ocr_correct"]):
                col = (128, 128, 128) if t == "O" else ((0, 0, 255) if ok else (220, 0, 0))
                d.rectangle(b, outline=col, width=2)
                d.text((b[0], max(0, b[1] - 10)), t.split("-")[-1][:14], fill=col)
            img.save(TB / f"audit_{rec['id']}.png")


def build_confidence_model():
    recs = []
    for level in TRACK_B_PLAN["train"]:
        recs += json.loads((TB / f"train_{level}.json").read_text())["records"]
    cm = ConfidenceModel.from_track_b(recs)
    cm.save(DATA / "conf_model.json")
    print("confidence pools:", cm.summary())
    return cm


def track_a_suites():
    suites = {"clean": {}}
    for t in ERROR_TYPES:
        for s in SEVERITIES:
            suites[f"{t}_{s}"] = {t: s}
    # error mixes never used in training (training applies one type at a time)
    suites["combo_medium"] = {t: "medium" for t in ERROR_TYPES}
    suites["combo_high"] = {t: "high" for t in ERROR_TYPES}
    return suites


def build_track_a(cm: ConfidenceModel):
    TA.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        refs = load_cord(split)
        out = {}
        for si, (name, types) in enumerate(track_a_suites().items()):
            recs = []
            for r in refs:
                rng = random.Random(1000 * si + int(r["id"].split("_")[1]) + (0 if split == "test" else 7777))
                c = corrupt(r, types, rng)
                c["conf"] = [cm.sample(not e, rng) for e in c["char_err"]]
                c.update(id=f"{r['id']}_A{name}", ref_id=r["id"], suite=name)
                recs.append(c)
            out[name] = recs
        (TA / f"{split}.json").write_text(json.dumps(out))
        print("track A", split, list(out))


if __name__ == "__main__":
    build_track_b()
    audit_overlays()
    cm = build_confidence_model()
    build_track_a(cm)
