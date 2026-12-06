"""Paired bootstrap confidence intervals over test receipts (seed-0 checkpoints).

Step 1 (slow, once): predict every test suite with each local seed-0 checkpoint and store
per-receipt entity counts -> results/per_receipt_seed0.json
Step 2 (fast): resample the 100 test receipts with replacement (the same draw for every
model and suite, so comparisons are paired) and report 95% intervals for the differences.

    python bootstrap_ci.py                 # both steps
    python bootstrap_ci.py --skip_predict  # step 2 only
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from rde.cord_data import PROJECT_ROOT
from rde.metrics import spans

OUT = PROJECT_ROOT / "results/per_receipt_seed0.json"
TA = [f"A:{t}_{s}" for t in ("char", "drop", "shift") for s in ("low", "medium", "high")]
UN = ["A:combo_medium", "A:combo_high"]
TB = ["B:clean", "B:low", "B:medium", "B:high"]
GROUPS = {"Clean": ["A:clean"], "Track A avg": TA, "Unseen combos": UN,
          "Combo high": ["A:combo_high"], "Track B avg": TB, "docTR high": ["D:high"]}
PAIRS = [("B2", "B1"), ("A2", "B2"), ("Full", "B2"), ("Full", "A2"), ("Fullv2", "Full"), ("Fullv2", "B1")]


def ref_of(rid: str) -> str:
    return rid.split("_A")[0].split("_B")[0].split("_D")[0]


def predict_all(variants):
    from rde.data import ReceiptStore, track_a_suites, track_b_suites
    from rde.encoding import Encoder
    from rde.evaluation import predict
    from rescore_ours import load
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    enc = Encoder()
    store = ReceiptStore("test", enc)
    suites = {**track_a_suites("test", store), **track_b_suites("test", store, enc)}
    doctr = track_b_suites("test", store, enc, levels=["high"], root="trackB_doctr", prefix="D")
    suites.update(doctr)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for v in variants:
        if v in out:
            print("have", v, flush=True); continue
        t0 = time.time()
        model = load(v, device)
        res = {}
        for name, recs in suites.items():
            per = {}
            for it in predict(model, enc, recs, device):
                g, p = set(spans(it["gold_tags"])), set(spans(it["pred_tags"]))
                c = per.setdefault(ref_of(it["id"]), [0, 0, 0])
                c[0] += len(g & p); c[1] += len(p); c[2] += len(g)
            res[name] = per
        out[v] = res
        OUT.write_text(json.dumps(out))
        print(f"{v} done in {time.time() - t0:.0f}s", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    return out


def f1(tp, npred, ngold):
    p = np.where(npred > 0, tp / np.maximum(npred, 1), 0.0)
    r = np.where(ngold > 0, tp / np.maximum(ngold, 1), 0.0)
    return np.where(p + r > 0, 200 * p * r / np.maximum(p + r, 1e-12), 0.0)


def bootstrap(data, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    refs = sorted({r for s in data[next(iter(data))].values() for r in s})
    n = len(refs)
    draws = rng.integers(0, n, size=(B, n))
    counts = np.stack([np.bincount(d, minlength=n) for d in draws])  # (B, n) multiplicities

    def group_scores(v, suites):
        point, boot = [], []
        for s in suites:
            arr = np.array([data[v][s].get(r, [0, 0, 0]) for r in refs], dtype=float)  # (n, 3)
            tot = arr.sum(0)
            point.append(float(f1(tot[0], tot[1], tot[2])))
            bt = counts @ arr  # (B, 3)
            boot.append(f1(bt[:, 0], bt[:, 1], bt[:, 2]))
        return np.mean(point), np.mean(boot, axis=0)

    res = {}
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        for gname, suites in GROUPS.items():
            if any(s not in data[a] for s in suites):
                continue
            pa, ba = group_scores(a, suites)
            pb, bb = group_scores(b, suites)
            d = ba - bb
            lo, hi = np.percentile(d, [2.5, 97.5])
            res[f"{a}-{b}|{gname}"] = dict(diff=pa - pb, lo=float(lo), hi=float(hi),
                                          p_le0=float((d <= 0).mean()), n_receipts=n)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["B1", "B2", "A2", "Full", "Fullv2"])
    ap.add_argument("--skip_predict", action="store_true")
    a = ap.parse_args()
    data = json.loads(OUT.read_text()) if a.skip_predict else predict_all(a.variants)
    res = bootstrap(data)
    (PROJECT_ROOT / "results/bootstrap_ci.json").write_text(json.dumps(res, indent=1))
    for k, d in res.items():
        print(f"{k:32s} {d['diff']:+6.2f}  95% CI [{d['lo']:+6.2f}, {d['hi']:+6.2f}]  P(diff<=0)={d['p_le0']:.3f}")


if __name__ == "__main__":
    main()
