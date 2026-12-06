"""Run an industry-standard system on the Track B test photos and score it like our models.

    python bench_external.py --system donut
    python bench_external.py --system qwen
    -> results/external_<system>.json, runs/external/<system>_preds.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from rde.cord_data import PROJECT_ROOT, iter_cord
from rde.values import official_gold
from rde.external import Donut, QwenVL, flatten_parse
from rde.metrics import field_counts, prf

LEVELS = ["clean", "low", "medium", "high"]


def example_parse():
    """CORD's own parse of the first training receipt: the one formatting example for the VLM."""
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("naver-clova-ix/cord-v2", repo_type="dataset", allow_patterns=["data/*.parquet"]))
    f = sorted((root / "data").glob("train-*.parquet"))[0]
    gt = pq.read_table(f, columns=["ground_truth"]).column("ground_truth")[0].as_py()
    return json.loads(gt)["gt_parse"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["donut", "qwen"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    sysm = Donut(device) if a.system == "donut" else QwenVL(device, example_parse())
    gold = {r["id"]: official_gold(r) for r in iter_cord("test")}  # CORD's values-only parse
    out_dir = PROJECT_ROOT / "runs" / "external"; out_dir.mkdir(parents=True, exist_ok=True)
    preds, results = {}, {"system": sysm.name, "hf_id": sysm.hf_id, "params": sysm.params, "levels": {}}
    times = []
    for level in LEVELS:
        recs = json.loads((PROJECT_ROOT / "data/trackB" / f"test_{level}.json").read_text())["records"][: a.limit]
        tpe = tpl = npred = ngold = perfect = 0
        for r in recs:
            img = Image.open(PROJECT_ROOT / r["image_path"]).convert("RGB")
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            parse, raw = sysm(img)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            pairs = flatten_parse(parse)
            e, l, p, g = field_counts(pairs, gold[r["ref_id"]])
            tpe += e; tpl += l; npred += p; ngold += g; perfect += int(e == p == g)
            preds[r["id"]] = {"pairs": pairs, "raw": raw[:4000]}
        results["levels"][level] = dict(field_value_f1=100 * prf(tpe, npred, ngold)[2],
                                        field_value_f1_lenient=100 * prf(tpl, npred, ngold)[2],
                                        receipt_exact=100 * perfect / max(1, len(recs)), n=len(recs))
        print(level, results["levels"][level], flush=True)
    results["latency_ms"] = 1000 * sum(times[3:]) / max(1, len(times) - 3)
    results["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    results["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    (PROJECT_ROOT / "results" / f"external_{a.system}.json").write_text(json.dumps(results, indent=2))
    (out_dir / f"{a.system}_preds.json").write_text(json.dumps(preds))
    print(json.dumps({k: v for k, v in results.items() if k != "levels"}, indent=1))


if __name__ == "__main__":
    main()
