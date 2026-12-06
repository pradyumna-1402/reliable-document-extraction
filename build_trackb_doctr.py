"""Track B with docTR instead of Tesseract, on the SAME degraded test photos.

    python build_trackb_doctr.py   -> data/trackB_doctr/test_{level}.json (+ audit.json)
"""
import json

from PIL import Image

from rde.cord_data import PROJECT_ROOT, bio_from_entities, load_cord
from rde.ocr_doctr import run_doctr
from rde.track_b import align

SRC, DST = PROJECT_ROOT / "data/trackB", PROJECT_ROOT / "data/trackB_doctr"
DST.mkdir(exist_ok=True)
refs = {r["id"]: r for r in load_cord("test")}
audit = {}
for level in ("clean", "low", "medium", "high"):
    recs_in = json.loads((SRC / f"test_{level}.json").read_text())["records"]
    out, agg = [], {}
    for r in recs_in:
        ref = refs[r["ref_id"]]
        img = Image.open(PROJECT_ROOT / r["image_path"]).convert("RGB")
        words, boxes, confs = run_doctr(img)
        keep, cats, ent, src, st = align(words, boxes, ref, r["angle"])
        for k, v in st.items():
            agg[k] = agg.get(k, 0) + v
        out.append(dict(id=r["id"].replace("_B", "_D"), split="test", W=ref["W"], H=ref["H"],
                        words=[words[k] for k in keep], boxes=[boxes[k] for k in keep],
                        conf=[confs[k] for k in keep], cats=cats, ent=ent, src=src,
                        tags=bio_from_entities(ent, cats),
                        ocr_correct=[(words[k] == ref["words"][s]) if s >= 0 else None for k, s in zip(keep, src)],
                        angle=r["angle"], level=level, ref_id=ref["id"], image_path=r["image_path"]))
    a = dict(reference_word_recall=agg["n_ref_recalled"] / agg["n_ref"],
             exact_text_of_matched=agg["n_exact_text"] / max(1, agg["n_matched"]),
             reference_words_read_exactly=agg["n_exact_text"] / agg["n_ref"],
             in_scope_frac=agg["n_in_scope"] / max(1, agg["n_ocr"]))
    audit[level] = a
    (DST / f"test_{level}.json").write_text(json.dumps({"audit": a, "records": out}))
    print(level, {k: round(v, 3) for k, v in a.items()}, flush=True)
(DST / "audit.json").write_text(json.dumps(audit, indent=2))
