"""Re-score our seed-0 checkpoints on the test suites with the current metrics
(adds lenient field-value F1) and time them end to end on the same GPU as the external systems.

    python rescore_ours.py --variants B1 B2 A2 Full Fullv2   -> results/ours_seed0_rescored.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from PIL import Image

from rde.cord_data import NUM_LABELS, PROJECT_ROOT
from rde.data import ReceiptStore, track_a_suites, track_b_suites
from rde.encoding import Encoder
from rde.evaluation import predict, score_suites
from rde.model import VARIANTS, RobustLayoutLMv3
from rde.quality import all_word_quality, gray_array
from rde.track_b import run_tesseract
from rde.cord_data import iter_cord
from rde.metrics import field_counts, prf, receipt_fields
from rde.values import load_key_vocab, official_gold, strip_keys


def values_only(items, gold_by_ref, vocab):
    """Field-value F1 against CORD's official values-only parse (keys stripped from our fields)."""
    E = L = P = G = perfect = 0
    for it in items:
        ref = it["id"].split("_A")[0].split("_B")[0].split("_D")[0]
        pairs = [(t, strip_keys(v, vocab)) for t, v, _ in receipt_fields(it["words"], it["pred_tags"])]
        pairs = [(t, v) for t, v in pairs if v]
        e, l, p, g = field_counts(pairs, gold_by_ref[ref])
        E += e; L += l; P += p; G += g; perfect += int(e == p == g)
    return dict(values_f1=100 * prf(E, P, G)[2], values_f1_lenient=100 * prf(L, P, G)[2],
                values_receipt_exact=100 * perfect / max(1, len(items)))


def load(variant, device):
    cfg = json.loads((PROJECT_ROOT / f"runs/{variant}_s0/config.json").read_text())
    kw = dict(VARIANTS[variant]); kw["mask_tau"] = cfg.get("mask_tau", kw.get("mask_tau"))
    kw["gate_mode"] = cfg.get("gate_mode", "scale")
    m = RobustLayoutLMv3(NUM_LABELS, **kw)
    sd = torch.load(PROJECT_ROOT / f"runs/{variant}_s0/best.pt", map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", choices=["tesseract", "doctr"], default="tesseract")
    ap.add_argument("--variants", nargs="+", default=["B1", "B2", "B3", "B4", "A1", "A2", "Full", "A1v2", "Fullv2"])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    enc = Encoder()
    store = ReceiptStore("test", enc)
    root = "trackB" if a.ocr == "tesseract" else "trackB_doctr"
    suites = {**track_a_suites("test", store), **track_b_suites("test", store, enc, root=root)}
    suites = {k: v for k, v in suites.items() if k in ("A:clean", "B:clean", "B:low", "B:medium", "B:high")}
    vocab = load_key_vocab()
    gold_by_ref = {r["id"]: official_gold(r) for r in iter_cord("test")}
    out = {"_ceiling": {}}
    for name, recs in suites.items():  # gold tags + key stripping: the best this post-processing allows
        items = [dict(id=r["id"], words=r["words"], pred_tags=r["tags"]) for r in recs]
        out["_ceiling"][name] = values_only(items, gold_by_ref, vocab)
    print("ceiling", json.dumps(out["_ceiling"]), flush=True)
    for v in a.variants:
        if not (PROJECT_ROOT / f"runs/{v}_s0/best.pt").exists():
            print("skip", v); continue
        model = load(v, device)
        res = score_suites(model, enc, suites, device)
        for name, recs in suites.items():
            res[name].update(values_only(predict(model, enc, recs, device), gold_by_ref, vocab))
        # end-to-end latency on raw photos: OCR + features + model (batch 1), if the OCR engine exists
        ts_ocr, ts_all = [], []
        ocr_fn = run_tesseract
        if a.ocr == "doctr":
            from rde.ocr_doctr import run_doctr as ocr_fn
        try:
            recs = json.loads((PROJECT_ROOT / "data/trackB/test_clean.json").read_text())["records"][:25]
            for r in recs:
                img = Image.open(PROJECT_ROOT / r["image_path"]).convert("RGB")
                t0 = time.perf_counter()
                words, boxes, conf = ocr_fn(img)
                t1 = time.perf_counter()
                rec = dict(id="x", words=words, boxes=boxes, tags=["O"] * len(words), conf=conf,
                           quality=all_word_quality(gray_array(img), boxes), W=img.width, H=img.height,
                           pixels=enc.pixels(img).half(), gold_fields=[], ocr_correct=None)
                predict(model, enc, [rec], device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ts_ocr.append(t1 - t0); ts_all.append(time.perf_counter() - t0)
        except Exception as e:  # no Tesseract on this machine
            print("latency skipped:", type(e).__name__)
        out[v] = {"suites": {k: {m: r[m] for m in ("entity_f1", "field_value_f1", "field_value_f1_lenient", "receipt_exact",
                                                     "values_f1", "values_f1_lenient", "values_receipt_exact")}
                             for k, r in res.items()},
                  "e2e_latency_ms": 1000 * sum(ts_all[3:]) / len(ts_all[3:]) if len(ts_all) > 3 else None,
                  "ocr_latency_ms": 1000 * sum(ts_ocr[3:]) / len(ts_ocr[3:]) if len(ts_ocr) > 3 else None,
                  "params": sum(p.numel() for p in model.parameters())}
        print(v, json.dumps(out[v]["suites"]), flush=True)
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None
    name = "ours_seed0_rescored.json" if a.ocr == "tesseract" else "ours_seed0_rescored_doctr.json"
    (PROJECT_ROOT / "results" / name).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
