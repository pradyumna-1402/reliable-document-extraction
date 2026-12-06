"""Run the whole study, resumably (finished runs are skipped).

    python run_experiments.py                 # tuning sweep, then 7 variants x 3 seeds
    python run_experiments.py --skip_tuning   # use the defaults / results/tuning.json as is
    python run_experiments.py --seeds 0       # one seed only

Stage 1 (validation only, seed 0, shorter schedule):
    lambda   in {0.5, 1, 2}           on A2   (consistency weight; shared by Full)
    tau      in {0.3, 0.5, 0.7}       on B4   (fixed masking threshold)
    gate_lr  in {3e-4, 1e-3, 3e-3}    on A1   (gate lr; also used for B3's projection)
Each variant gets a comparable tuning budget (3 runs of its one extra knob).
Stage 2: every variant, seeds 0..2, full schedule, test on all suites.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS, RES = ROOT / "runs", ROOT / "results"
PY = sys.executable
ORDER = ["B1", "B2", "B3", "B4", "A1", "A2", "Full"]

TUNE = {
    "lam": ("A2", [0.5, 1.0, 2.0]),
    "mask_tau": ("B4", [0.3, 0.5, 0.7]),
    "gate_lr": ("A1", [3e-4, 1e-3, 3e-3]),
}
DEFAULTS = {"lam": 1.0, "mask_tau": 0.5, "gate_lr": 1e-3}


def run(args: list[str], out: Path, log_name="stdout.log") -> int:
    out.mkdir(parents=True, exist_ok=True)
    print(time.strftime("%H:%M"), "RUN", " ".join(args), flush=True)
    with open(out / log_name, "w") as f:
        return subprocess.call([PY, str(ROOT / "train.py"), *args, "--out", str(out)], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)


def best_val(out: Path) -> float | None:
    f = out / "log.jsonl"
    if not f.exists():
        return None
    vals = [json.loads(l).get("val_select") for l in f.read_text().splitlines()]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def tune(steps: int) -> dict:
    RES.mkdir(exist_ok=True)
    tf = RES / "tuning.json"
    chosen = json.loads(tf.read_text()) if tf.exists() else {}
    for knob, (variant, values) in TUNE.items():
        if knob in chosen and "choice" in chosen[knob]:
            continue
        scores = {}
        for v in values:
            out = RUNS / "tuning" / f"{variant}_{knob}{v}"
            if best_val(out) is None or not (out / "done").exists():
                code = run(["--variant", variant, "--seed", "0", "--steps", str(steps), "--no_test",
                            f"--{knob}", str(v)], out)
                if code != 0:
                    raise SystemExit(f"tuning run failed: {out}")
                (out / "done").touch()
                (out / "best.pt").unlink(missing_ok=True)
            scores[str(v)] = best_val(out)
        best = max(scores, key=lambda k: scores[k])
        chosen[knob] = {"variant": variant, "val_select": scores, "choice": float(best)}
        tf.write_text(json.dumps(chosen, indent=2))
        print("TUNED", knob, scores, "->", best, flush=True)
    return {k: v["choice"] for k, v in chosen.items()}


def tune_specs(steps):
    return [(knob, variant, v, ["--variant", variant, "--seed", "0", "--steps", str(steps), "--no_test",
                                f"--{knob}", str(v)], RUNS / "tuning" / f"{variant}_{knob}{v}")
            for knob, (variant, values) in TUNE.items() for v in values]


def choose() -> dict:
    """Pick each knob's value from finished tuning runs and write results/tuning.json."""
    RES.mkdir(exist_ok=True)
    chosen = {}
    for knob, (variant, values) in TUNE.items():
        scores = {str(v): best_val(RUNS / "tuning" / f"{variant}_{knob}{v}") for v in values}
        ok = {k: x for k, x in scores.items() if x is not None}
        if not ok:
            raise SystemExit(f"no finished tuning runs for {knob}")
        chosen[knob] = {"variant": variant, "val_select": scores, "choice": float(max(ok, key=ok.get))}
    (RES / "tuning.json").write_text(json.dumps(chosen, indent=2))
    return {k: v["choice"] for k, v in chosen.items()}


def main_specs(hp, seeds, variants, steps, keep_seed):
    specs = []
    for seed in seeds:
        for variant in variants:
            args = ["--variant", variant, "--seed", str(seed), "--steps", str(steps),
                    "--lam", str(hp["lam"]), "--gate_lr", str(hp["gate_lr"])]
            if variant == "B4":
                args += ["--mask_tau", str(hp["mask_tau"])]
            if seed == keep_seed:
                args += ["--keep_ckpt"]
            specs.append((args, RUNS / f"{variant}_s{seed}"))
    return specs


# ---------------------------------------------------------------- gate v2 follow-up (post hoc)
V2_TUNE = [("interp", 0.0), ("scale", 0.1), ("scale", 1.0), ("interp", 0.1), ("interp", 1.0)]


def v2_hp():
    tf = RES / "tuning.json"
    return {**DEFAULTS, **({k: v["choice"] for k, v in json.loads(tf.read_text()).items()} if tf.exists() else {})}


def v2_tune_specs(steps):
    hp = v2_hp()
    return [(["--variant", "Fullv2", "--seed", "0", "--steps", str(steps), "--no_test", "--lam", str(hp["lam"]),
              "--gate_lr", str(hp["gate_lr"]), "--gate_mode", m, "--gate_sup_w", str(w)],
             RUNS / "tuning_v2" / f"Fullv2_{m}_sup{w}") for m, w in V2_TUNE]


def v2_choose(steps):
    tf = RES / "tuning_v2.json"
    if tf.exists():
        return json.loads(tf.read_text())["choice"]
    scores = {f"{m}_sup{w}": best_val(RUNS / "tuning_v2" / f"Fullv2_{m}_sup{w}") for m, w in V2_TUNE}
    ok = {k: v for k, v in scores.items() if v is not None}
    best = max(ok, key=ok.get)
    m, w = dict((f"{m}_sup{w}", (m, w)) for m, w in V2_TUNE)[best]
    out = {"val_select": scores, "choice": {"gate_mode": m, "gate_sup_w": w}}
    tf.write_text(json.dumps(out, indent=2))
    return out["choice"]


def v2_main_specs(seeds, steps):
    hp, c = v2_hp(), v2_choose(steps)
    return [(["--variant", v, "--seed", str(s), "--steps", str(steps), "--lam", str(hp["lam"]),
              "--gate_lr", str(hp["gate_lr"]), "--gate_mode", c["gate_mode"], "--gate_sup_w", str(c["gate_sup_w"])]
             + (["--keep_ckpt"] if s == 0 else []), RUNS / f"{v}_s{s}")
            for s in seeds for v in ("Fullv2", "A1v2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "main", "v2tune", "v2main"], help="cluster mode: run one array task of a stage")
    ap.add_argument("--index", type=int, help="array task index for --stage")
    ap.add_argument("--choose", action="store_true", help="only write results/tuning.json from tuning runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=ORDER)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--tune_steps", type=int, default=500)
    ap.add_argument("--skip_tuning", action="store_true")
    ap.add_argument("--keep_ckpt_seed", type=int, default=0, help="keep best.pt of this seed (for the demo)")
    a = ap.parse_args()

    if a.choose:
        print(choose()); return
    if a.stage == "tune":  # one tuning run per array task (indices 0..8)
        knob, variant, v, args, out = tune_specs(a.tune_steps)[a.index]
        code = run(args, out)
        if code == 0:
            (out / "done").touch(); (out / "best.pt").unlink(missing_ok=True)
        raise SystemExit(code)
    if a.stage == "v2tune":  # gate v2 tuning, indices 0..4
        args, out = v2_tune_specs(a.tune_steps)[a.index]
        code = run(args, out)
        if code == 0:
            (out / "done").touch(); (out / "best.pt").unlink(missing_ok=True)
        raise SystemExit(code)
    if a.stage == "v2main":  # gate v2 test runs, indices 0..5
        args, out = v2_main_specs(a.seeds, a.steps)[a.index]
        if (out / "test_metrics.json").exists():
            return
        raise SystemExit(run(args, out))
    if a.stage == "main":  # one main run per array task (indices 0..20)
        tf = RES / "tuning.json"
        hp = {**DEFAULTS, **(choose() if not tf.exists() else
                             {k: v["choice"] for k, v in json.loads(tf.read_text()).items()})}
        args, out = main_specs(hp, a.seeds, a.variants, a.steps, a.keep_ckpt_seed)[a.index]
        if (out / "test_metrics.json").exists():
            return
        raise SystemExit(run(args, out))

    if a.skip_tuning:
        tf = RES / "tuning.json"
        hp = {**DEFAULTS, **({k: v["choice"] for k, v in json.loads(tf.read_text()).items()} if tf.exists() else {})}
    else:
        hp = {**DEFAULTS, **tune(a.tune_steps)}
    print("hyper-parameters:", hp, flush=True)

    for seed in a.seeds:            # seed-major: a full set of variants exists early
        for variant in a.variants:
            out = RUNS / f"{variant}_s{seed}"
            if (out / "test_metrics.json").exists():
                continue
            args = ["--variant", variant, "--seed", str(seed), "--steps", str(a.steps),
                    "--lam", str(hp["lam"]), "--gate_lr", str(hp["gate_lr"])]
            if variant == "B4":
                args += ["--mask_tau", str(hp["mask_tau"])]
            if seed == a.keep_ckpt_seed:
                args += ["--keep_ckpt"]
            code = run(args, out)
            print(time.strftime("%H:%M"), "DONE" if code == 0 else f"FAILED({code})", out.name, flush=True)
    subprocess.call([PY, str(ROOT / "analyze.py")], cwd=ROOT)


if __name__ == "__main__":
    main()
