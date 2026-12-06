"""Run a model over evaluation suites and score it with rde.metrics."""
from __future__ import annotations

import contextlib
import time

import numpy as np
import torch

from .cord_data import ID2LABEL
from .encoding import Encoder, collate
from .metrics import auroc, evaluate_suite, review_summary


EVAL_BS = 8


def autocast(device):
    if device.type in ("mps", "cuda"):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def predict(model, encoder: Encoder, records: list[dict], device, bs: int = EVAL_BS) -> list[dict]:
    """Per-word predictions. Long receipts are split into chunks; every batch is padded
    to (bs, SEQ_LEN) so the GPU sees a single shape."""
    model.eval()
    jobs = []  # (record index, word offset, enc)
    for ri, r in enumerate(records):
        for off, e in encoder.encode_chunks(r["words"], r["boxes"], r["W"], r["H"], r["tags"], r["conf"], r["quality"]):
            jobs.append((ri, off, e))
    n_words = [len(r["words"]) for r in records]
    pred = [[0] * n for n in n_words]
    maxp = [[0.0] * n for n in n_words]
    review = [[1.0] * n for n in n_words]
    gval = [[None] * n for n in n_words]
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        batch = collate([e for _, _, e in chunk], [records[ri]["pixels"] for ri, _, _ in chunk],
                        encoder.tok.pad_token_id, batch_to=bs)
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device):
            out = model(**batch)
        probs = out["logits"].float().softmax(-1).cpu()
        rv = torch.sigmoid(out["review_logit"].float()).cpu()
        g = out["g"].float().cpu() if out["g"] is not None else None
        first = batch["first"].cpu()
        widx = batch["word_index"].cpu()
        for b, (ri, off, e) in enumerate(chunk):
            for t in torch.nonzero(first[b]).flatten().tolist():
                w = off + int(widx[b, t])
                if w >= n_words[ri]:
                    continue
                p = probs[b, t]
                pred[ri][w] = int(p.argmax()); maxp[ri][w] = float(p.max())
                review[ri][w] = float(rv[b, t])
                if g is not None:
                    gval[ri][w] = float(g[b, t])
    if device.type == "mps":
        torch.mps.empty_cache()
    items = []
    for ri, r in enumerate(records):
        items.append(dict(
            id=r["id"], words=r["words"], gold_tags=r["tags"], pred_tags=[ID2LABEL[x] for x in pred[ri]],
            gold_fields=r["gold_fields"], conf=list(r["conf"]), maxp=maxp[ri], review=review[ri],
            g=gval[ri], ocr_correct=r.get("ocr_correct"),
        ))
    return items


def score_suites(model, encoder, suites: dict[str, list[dict]], device, keep_raw=False) -> dict:
    results, raw = {}, {}
    for name, recs in suites.items():
        items = predict(model, encoder, recs, device)
        m = evaluate_suite(items)
        rows = m.pop("review_rows")
        m["review"] = review_summary(rows)
        results[name] = m
        if keep_raw:
            gate_rows = []
            for it in items:
                if it["ocr_correct"] is None:
                    continue
                for gv, c, ok in zip(it["g"], it["conf"], it["ocr_correct"]):
                    if ok is not None:
                        gate_rows.append((gv, c, int(ok)))
            raw[name] = dict(review_rows=rows, gate_rows=gate_rows)
    return (results, raw) if keep_raw else results


def gate_summary(raw: dict, prefix="B:") -> dict:
    """How well g (and raw confidence) separate misread from correctly read words."""
    out = {}
    for name, d in raw.items():
        if not name.startswith(prefix):
            continue
        rows = [r for r in d["gate_rows"] if r[0] is not None]
        if not rows:
            continue
        a = np.array(rows, dtype=float)
        wrong, right = a[a[:, 2] == 0], a[a[:, 2] == 1]
        out[name] = dict(
            n_words=len(a), frac_wrong=float(len(wrong) / len(a)),
            mean_g_wrong=float(wrong[:, 0].mean()) if len(wrong) else None,
            mean_g_right=float(right[:, 0].mean()) if len(right) else None,
            auroc_g=auroc(-wrong[:, 0], -right[:, 0]),       # low g should mean misread
            auroc_conf=auroc(-wrong[:, 1], -right[:, 1]),
        )
    return out


def mps_peak_mb():
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2**20
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2**20
    return None


@torch.no_grad()
def latency(model, encoder, records, device, n=30):
    """Mean per-receipt model latency (batch 1, preprocessing included)."""
    model.eval()
    ts = []
    for r in records[:n]:
        t = time.perf_counter()
        e = encoder.encode(r["words"], r["boxes"], r["W"], r["H"], None, r["conf"], r["quality"])
        b = collate([e], [r["pixels"]], encoder.tok.pad_token_id)
        b = {k: v.to(device) for k, v in b.items()}
        with autocast(device):
            out = model(**b)
        out["logits"].argmax(-1).cpu()
        ts.append(time.perf_counter() - t)
    return float(np.mean(ts[3:])) * 1000
