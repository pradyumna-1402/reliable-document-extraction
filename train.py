"""Train one variant with one seed, pick the best validation checkpoint, test it.

    python train.py --variant Full --seed 0
    python train.py --variant B2 --seed 1 --steps 1000 --bs 8

Writes runs/<variant>_s<seed>/: config.json, log.jsonl, best.pt, test_metrics.json, test_raw.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rde.confidence import ConfidenceModel
from rde.cord_data import NUM_LABELS, PROJECT_ROOT
from rde.data import DATA, PairedSampler, ReceiptStore, track_a_suites, track_b_suites
from rde.encoding import SEQ_LEN, Encoder, collate
from rde.evaluation import autocast, gate_summary, latency, mps_peak_mb, score_suites
from rde.model import VARIANTS, RobustLayoutLMv3, consistency_loss

VAL_SELECT = ["A:clean", "A:combo_medium", "B:medium"]  # checkpoint selection suites (val split)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=16,
                    help="sequences per step: B1 uses bs clean receipts, augmented variants bs/2 receipts x 2 copies")
    ap.add_argument("--micro", type=int, default=0,
                    help="sequences per micro-batch; 0 = auto (8 on Apple MPS with accumulation, bs on CUDA)")
    ap.add_argument("--max_step_sec", type=float, default=120, help="abort if one step is this slow (GPU memory thrash)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gate_lr", type=float, default=1e-3, help="lr of the gate / confidence projection")
    ap.add_argument("--head_lr", type=float, default=1e-4, help="lr of the review head")
    ap.add_argument("--lam", type=float, default=1.0, help="consistency loss weight")
    ap.add_argument("--gate_mode", default="scale", choices=["scale", "interp"], help="gate v2: scale or interpolate to <unk>")
    ap.add_argument("--gate_sup_w", type=float, default=0.0, help="gate v2: weight of the supervised gate loss")
    ap.add_argument("--mask_tau", type=float, default=None, help="override B4 threshold")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--keep_ckpt", action="store_true", help="keep best.pt after testing")
    return ap.parse_args()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def micro_step(model, sampler, cfg, args, pad, device):
    """One micro-batch of exactly args.micro sequences (fixed GPU shape)."""
    n_receipts = args.micro // 2 if cfg["augment"] else args.micro
    samples = [sampler.sample() for _ in range(n_receipts)]
    encs, pix = [s[0] for s in samples], [s[2] for s in samples]
    n_clean = len(encs)
    pair_idx = torch.zeros((n_clean, SEQ_LEN), dtype=torch.long)
    pair_mask = torch.zeros((n_clean, SEQ_LEN), dtype=torch.bool)
    if cfg["augment"]:
        for i, s in enumerate(samples):
            encs.append(s[1]); pix.append(s[2])
            for a, b in s[3]:
                pair_idx[i, b] = a; pair_mask[i, b] = True
    batch = {k: v.to(device) for k, v in collate(encs, pix, pad, batch_to=args.micro).items()}
    if len(encs) < args.micro:  # odd micro size only; keep padded rows out of the loss
        batch["labels"][len(encs):] = -100
    with autocast(device):
        o = model(**batch)
    logits = o["logits"].float()
    labels = batch["labels"]
    loss_label = F.cross_entropy(logits.reshape(-1, NUM_LABELS), labels.reshape(-1), ignore_index=-100)
    loss = loss_label
    loss_cons = torch.zeros((), device=device)
    if cfg["consistency"]:
        loss_cons = consistency_loss(logits[:n_clean], logits[n_clean:2 * n_clean],
                                     pair_idx.to(device), pair_mask.to(device))
        loss = loss + args.lam * loss_cons
    # review head: is this word's extracted value wrong (wrong label or misread text)?
    valid = labels != -100
    target = ((logits.detach().argmax(-1) != labels) | batch["text_err"]).float()
    vm = valid.float()  # masked mean keeps shapes fixed (no boolean indexing)
    loss_rev = (F.binary_cross_entropy_with_logits(o["review_logit"].float(), target, reduction="none")
                * vm).sum() / vm.sum().clamp_min(1.0)
    loss = loss + loss_rev
    if cfg.get("gate_sup_w", 0) > 0 and o["g"] is not None:
        # supervised gate: g should be ~1 for correctly read words, ~0 for misread ones
        # (Track A knows which words it corrupted; their confidences come from real OCR pools)
        wm = (batch["word_index"] >= 0).float()
        gt = 1.0 - batch["text_err"].float()
        gl = F.binary_cross_entropy(o["g"].float().clamp(1e-5, 1 - 1e-5), gt, reduction="none")
        loss = loss + cfg["gate_sup_w"] * (gl * wm).sum() / wm.sum().clamp_min(1.0)
    return o, batch, loss, loss_label, loss_cons, loss_rev


def main():
    args = get_args()
    cfg = dict(VARIANTS[args.variant])
    if cfg.get("gate_v2"):
        cfg["gate_mode"], cfg["gate_sup_w"] = args.gate_mode, args.gate_sup_w
    else:
        cfg["gate_mode"], cfg["gate_sup_w"] = "scale", 0.0
    if args.mask_tau is not None:
        cfg["mask_tau"] = args.mask_tau
    out = Path(args.out or PROJECT_ROOT / "runs" / f"{args.variant}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), **cfg}, indent=2))
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    if args.micro <= 0:
        args.micro = 8 if device.type == "mps" else args.bs
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", "micro", args.micro, flush=True)

    encoder = Encoder()
    train_store = ReceiptStore("train", encoder)
    val_store = ReceiptStore("val", encoder)
    cm = ConfidenceModel.load(DATA / "conf_model.json")
    sampler = PairedSampler(train_store, encoder, cm, augment=cfg["augment"], seed=args.seed)
    val_suites = {**track_a_suites("val", val_store), **track_b_suites("val", val_store, encoder)}
    val_suites = {k: v for k, v in val_suites.items() if k in VAL_SELECT}

    model = RobustLayoutLMv3(NUM_LABELS, **cfg).to(device)
    gate_params = list(model.gate.parameters()) if model.gate is not None else []
    gate_params += [model.unk] if model.unk is not None else []
    gate_params += list(model.conf_proj.parameters()) if model.conf_proj is not None else []
    head_params = list(model.review.parameters())
    special = {id(p) for p in gate_params + head_params}
    main_params = [p for p in model.parameters() if id(p) not in special]
    groups = [dict(params=main_params, lr=args.lr), dict(params=head_params, lr=args.head_lr)]
    if gate_params:
        groups.append(dict(params=gate_params, lr=args.gate_lr))
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warm = max(1, int(args.warmup * args.steps))

    def lr_mult(step):
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (args.steps - step) / max(1, args.steps - warm))

    pad = encoder.tok.pad_token_id
    best, best_step = -1.0, -1
    log = open(out / "log.jsonl", "w")
    t0 = time.time()
    for step in range(args.steps):
        model.train()
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * lr_mult(step)
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        accum = max(1, args.bs // args.micro)
        for _ in range(accum):
            o, batch, loss, loss_label, loss_cons, loss_rev = micro_step(
                model, sampler, cfg, args, pad, device)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        if time.time() - ts > args.max_step_sec and step > 2:
            raise SystemExit(f"step {step} took {time.time() - ts:.0f}s: GPU memory is thrashing, aborting")

        if step % 10 == 0:
            rec = dict(step=step, loss=loss.item(), label=loss_label.item(), cons=loss_cons.item(),
                       review=loss_rev.item(), sec=round(time.time() - t0, 1))
            if o["g"] is not None:
                wm = (batch["word_index"] >= 0).float()
                rec["g_mean"] = ((o["g"] * wm).sum() / wm.sum()).item()
            if device.type == "mps":
                rec["gpu_gb"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
            rec["step_sec"] = round(time.time() - ts, 2)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            res = score_suites(model, encoder, val_suites, device)
            sel = float(np.mean([res[k]["entity_f1"] for k in VAL_SELECT if k in res]))
            rec = dict(step=step + 1, val={k: round(v["entity_f1"], 2) for k, v in res.items()}, val_select=sel)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            if sel > best:
                best, best_step = sel, step + 1
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                           out / "best.pt")
    train_min = (time.time() - t0) / 60
    train_peak = mps_peak_mb()
    print(f"done training in {train_min:.1f} min; best val {best:.2f} at step {best_step}")
    if args.no_test:
        return

    # ---------------- test with the best checkpoint
    sd = torch.load(out / "best.pt", map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    del train_store, sampler
    test_store = ReceiptStore("test", encoder)
    test_suites = {**track_a_suites("test", test_store), **track_b_suites("test", test_store, encoder)}
    results, raw = score_suites(model, encoder, test_suites, device, keep_raw=True)
    summary = dict(
        variant=args.variant, seed=args.seed, best_val=best, best_step=best_step,
        train_minutes=train_min, train_peak_mb=train_peak,
        latency_ms=latency(model, encoder, test_suites["B:clean"], device),
        infer_peak_mb=mps_peak_mb(), params=model.added_parameters(),
        gate=gate_summary(raw) if cfg["gate"] else None,
        suites=results,
    )
    (out / "test_metrics.json").write_text(json.dumps(summary, indent=2))
    (out / "test_raw.json").write_text(json.dumps(raw))
    for k, v in results.items():
        print(f"{k:18s} entity F1 {v['entity_f1']:6.2f}  field-value F1 {v['field_value_f1']:6.2f}")
    if not args.keep_ckpt:
        (out / "best.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
