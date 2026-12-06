"""Aggregate runs/<variant>_s<seed>/test_metrics.json into tables and plots.

    python analyze.py            -> results/summary.md, results/*.csv, results/fig_*.png
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rde.metrics import risk_coverage

ROOT = Path(__file__).resolve().parent
RUNS, RES = ROOT / "runs", ROOT / "results"
ORDER = ["B1", "B2", "B3", "B4", "A1", "A2", "Full", "A1v2", "Fullv2"]
NAMES = {"B1": "B1 clean", "B2": "B2 aug", "B3": "B3 conf-feature", "B4": "B4 conf-mask",
         "A1": "A1 gate", "A2": "A2 consistency", "Full": "Full",
         "A1v2": "A1-v2 gate v2 (post hoc)", "Fullv2": "Full-v2 (post hoc)"}
COLORS = {"B1": "#9aa0a6", "B2": "#5f6368", "B3": "#e8a33d", "B4": "#c5862b",
          "A1": "#4c8bd6", "A2": "#38a37f", "Full": "#7a0019", "A1v2": "#8e6bd6", "Fullv2": "#e0457b"}
TRACK_A_CORRUPT = [f"A:{t}_{s}" for t in ("char", "drop", "shift") for s in ("low", "medium", "high")]
UNSEEN = ["A:combo_medium", "A:combo_high"]
TRACK_B = ["B:clean", "B:low", "B:medium", "B:high"]


def load():
    runs = defaultdict(list)
    for f in sorted(RUNS.glob("*_s*/test_metrics.json")):
        m = json.loads(f.read_text())
        raw_f = f.with_name("test_raw.json")
        m["_raw"] = json.loads(raw_f.read_text()) if raw_f.exists() else None
        runs[m["variant"]].append(m)
    return runs


def ms(vals):
    a = np.array(vals, dtype=float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def fmt(vals):
    m, s = ms(vals)
    return f"{m:.2f} ± {s:.2f}" if len(vals) > 1 else f"{m:.2f}"


def metric(run, suite, key="entity_f1"):
    return run["suites"][suite][key]


def main_table(runs):
    rows = []
    hdr = ["Model", "seeds", "Clean F1", "Track A avg F1", "Worst-condition F1", "Clean→corrupt drop",
           "Unseen combos F1", "Track B avg F1", "Track B high F1", "Field-value F1 (B avg)"]
    for v in ORDER:
        if v not in runs:
            continue
        R = runs[v]
        clean = [metric(r, "A:clean") for r in R]
        aavg = [np.mean([metric(r, s) for s in TRACK_A_CORRUPT]) for r in R]
        worst = [min(metric(r, s) for s in TRACK_A_CORRUPT + UNSEEN + TRACK_B) for r in R]
        drop = [c - a for c, a in zip(clean, aavg)]
        unseen = [np.mean([metric(r, s) for s in UNSEEN]) for r in R]
        bavg = [np.mean([metric(r, s) for s in TRACK_B]) for r in R]
        bhigh = [metric(r, "B:high") for r in R]
        fv = [np.mean([metric(r, s, "field_value_f1") for s in TRACK_B]) for r in R]
        rows.append([NAMES[v], str(len(R)), fmt(clean), fmt(aavg), fmt(worst), fmt(drop), fmt(unseen),
                     fmt(bavg), fmt(bhigh), fmt(fv)])
    return hdr, rows


def suite_table(runs, key="entity_f1"):
    suites = ["A:clean"] + TRACK_A_CORRUPT + UNSEEN + TRACK_B
    hdr = ["Suite"] + [v for v in ORDER if v in runs]
    rows = []
    for s in suites:
        rows.append([s] + [f"{ms([metric(r, s, key) for r in runs[v]])[0]:.2f}" for v in ORDER if v in runs])
    return hdr, rows


def efficiency_table(runs):
    hdr = ["Model", "Added params (gate/proj)", "% of model", "Latency ms (model)", "OCR ms", "Train min", "Peak mem MB"]
    rows = []
    ocr_ms = None
    lat = RES / "ocr_latency.json"
    if lat.exists():
        ocr_ms = json.loads(lat.read_text())["tesseract_ms"]
    for v in ORDER:
        if v not in runs:
            continue
        R = runs[v]
        p = R[0]["params"]
        added = p["gate"] + p["conf_proj"]
        total = p["backbone"] + p["classifier"] + added
        rows.append([NAMES[v], f"{added}", f"{100 * added / total:.4f}",
                     fmt([r["latency_ms"] for r in R]), f"{ocr_ms:.0f}" if ocr_ms else "–",
                     fmt([r["train_minutes"] for r in R]),
                     f"{np.mean([r['train_peak_mb'] or 0 for r in R]):.0f}"])
    return hdr, rows


def review_table(runs, variant="Full"):
    """Pool fields over all corrupted suites (A and B) for each seed."""
    if variant not in runs:
        return None, None
    hdr = ["Scorer", "AURC ↓", "Error @80% coverage ↓", "Error @90% coverage ↓", "Coverage at conf-threshold error ↑"]
    per = defaultdict(lambda: defaultdict(list))
    from rde.metrics import review_summary
    for r in runs[variant]:
        rows = []
        for s in TRACK_A_CORRUPT + UNSEEN + TRACK_B:
            rows += r["_raw"][s]["review_rows"]
        summ = review_summary(rows)
        for sc in ("review", "conf", "maxp"):
            per[sc]["aurc"].append(100 * summ[sc]["aurc"])
            per[sc]["r80"].append(100 * summ[sc]["risk@80"])
            per[sc]["r90"].append(100 * summ[sc]["risk@90"])
            per[sc]["cov"].append(100 * summ[sc]["coverage_at_conf_risk80"])
    label = {"review": "Review head (ours)", "conf": "Mean OCR confidence", "maxp": "Classifier max-prob"}
    rows = [[label[sc], fmt(d["aurc"]), fmt(d["r80"]), fmt(d["r90"]), fmt(d["cov"])] for sc, d in per.items()]
    return hdr, rows


def gate_table(runs):
    hdr = ["Model", "Suite", "mean g (misread)", "mean g (read right)", "AUROC g", "AUROC raw conf"]
    rows = []
    for v in ("A1", "Full", "A1v2", "Fullv2"):
        for s in TRACK_B:
            vals = [r["gate"][s] for r in runs.get(v, []) if r.get("gate") and s in r["gate"]]
            if not vals:
                continue
            rows.append([NAMES[v], s, fmt([x["mean_g_wrong"] for x in vals]), fmt([x["mean_g_right"] for x in vals]),
                         fmt([x["auroc_g"] for x in vals]), fmt([x["auroc_conf"] for x in vals])])
    return hdr, rows


LEVELS = ["clean", "low", "medium", "high"]
EXT_NAMES = {"donut": "Donut (OCR-free, CORD fine-tuned)", "qwen": "Qwen2.5-VL-7B (zero-shot VLM)"}


def _ours_rows(ours, tag, variants=("B1", "B2", "A2", "Full", "Fullv2"), ceiling_label=""):
    rows = []
    for v in variants:
        if v not in ours:
            continue
        S = ours[v]["suites"]
        rows.append([f"Ours {NAMES[v]} + {tag}", f"{ours[v]['params'] / 1e6:.0f}M"]
                    + [f"{S['B:' + l]['values_f1']:.1f}" for l in LEVELS]
                    + [f"{np.mean([S['B:' + l]['values_f1'] for l in LEVELS]):.1f}",
                       f"{np.mean([S['B:' + l]['values_f1_lenient'] for l in LEVELS]):.1f}",
                       f"{S['A:clean']['values_f1']:.1f}"])
    c = ours.get("_ceiling", {})
    if c:
        rows.append([f"Ceiling: gold tags + key stripping on {tag} words", "–"]
                    + [f"{c['B:' + l]['values_f1']:.1f}" for l in LEVELS]
                    + [f"{np.mean([c['B:' + l]['values_f1'] for l in LEVELS]):.1f}",
                       f"{np.mean([c['B:' + l]['values_f1_lenient'] for l in LEVELS]):.1f}",
                       f"{c['A:clean']['values_f1']:.1f}"])
    return rows


def external_table():
    """Same test photos, same scorer: field-value F1 against CORD's official values-only parse."""
    hdr = ["System", "Params", "Clean photo", "Low", "Medium", "High", "Avg (photos)", "Lenient avg",
           "Gold OCR text"]
    rows = []
    for key in ("donut", "qwen"):
        f = RES / f"external_{key}.json"
        if not f.exists():
            continue
        e = json.loads(f.read_text())
        L = e["levels"]
        rows.append([EXT_NAMES[key], f"{e['params'] / 1e6:.0f}M"] + [f"{L[l]['field_value_f1']:.1f}" for l in LEVELS]
                    + [f"{np.mean([L[l]['field_value_f1'] for l in LEVELS]):.1f}",
                       f"{np.mean([L[l]['field_value_f1_lenient'] for l in LEVELS]):.1f}", "n/a"])
    for fname, tag in (("ours_seed0_rescored_doctr.json", "docTR"), ("ours_seed0_rescored.json", "Tesseract")):
        f = RES / fname
        if f.exists():
            rows += _ours_rows(json.loads(f.read_text()), tag)
    return (hdr, rows) if rows else (None, None)


def plot_external():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, c in (("donut", "#1f77b4"), ("qwen", "#9467bd")):
        f = RES / f"external_{key}.json"
        if f.exists():
            L = json.loads(f.read_text())["levels"]
            ax.plot(LEVELS, [L[l]["field_value_f1"] for l in LEVELS], marker="o", lw=2.2, color=c, label=EXT_NAMES[key])
    for fname, tag, ls in (("ours_seed0_rescored_doctr.json", "docTR", "-"), ("ours_seed0_rescored.json", "Tesseract", "--")):
        f = RES / fname
        if not f.exists():
            continue
        ours = json.loads(f.read_text())
        for v in ("B1", "Fullv2"):
            if v in ours:
                S = ours[v]["suites"]
                ax.plot(LEVELS, [S["B:" + l]["values_f1"] for l in LEVELS], marker="o", ls=ls,
                        lw=2.4 if v == "Fullv2" else 1.4, color=COLORS[v], label=f"Ours {NAMES[v]} + {tag}")
    ax.set_xlabel("Photo degradation (Track B)"); ax.set_ylabel("Field-value F1 (official CORD values)")
    ax.set_title("End-to-end comparison with industry-standard systems (test split)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="lower left"); ax.set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(RES / "fig_external_comparison.png", dpi=180); plt.close(fig)


def md(hdr, rows):
    if not hdr:
        return ""
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def csv(path, hdr, rows):
    import csv as _csv
    with open(path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(hdr); w.writerows(rows)


# ------------------------------------------------------------------ plots

def plot_severity(runs):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    titles = {"char": "Character swaps", "drop": "Missing words", "shift": "Shifted boxes / order"}
    for ax, t in zip(axes[:3], ("char", "drop", "shift")):
        xs = ["clean", "low", "medium", "high"]
        for v in ORDER:
            if v not in runs:
                continue
            suites = ["A:clean"] + [f"A:{t}_{s}" for s in xs[1:]]
            m = [ms([metric(r, s) for r in runs[v]]) for s in suites]
            ax.errorbar(xs, [a for a, _ in m], yerr=[b for _, b in m], label=NAMES[v], color=COLORS[v],
                        lw=2.4 if v == "Full" else 1.4, marker="o", ms=4, capsize=2)
        ax.set_title(titles[t]); ax.grid(alpha=0.3)
    ax = axes[3]
    xs = ["clean", "low", "medium", "high"]
    for v in ORDER:
        if v not in runs:
            continue
        m = [ms([metric(r, f"B:{s}") for r in runs[v]]) for s in xs]
        ax.errorbar(xs, [a for a, _ in m], yerr=[b for _, b in m], color=COLORS[v],
                    lw=2.4 if v == "Full" else 1.4, marker="o", ms=4, capsize=2)
    ax.set_title("Track B: real OCR (photo degradation)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Entity F1"); axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Entity F1 by error type and severity (mean ± std over seeds)")
    fig.tight_layout(); fig.savefig(RES / "fig_f1_by_severity.png", dpi=180); plt.close(fig)


def plot_gate(runs, v="Full", suffix=""):
    if v not in runs or runs[v][0]["_raw"] is None:
        return
    rows = []
    for s in TRACK_B:
        rows += [r for r in runs[v][0]["_raw"][s]["gate_rows"] if r[0] is not None]
    if not rows:
        return
    a = np.array(rows, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lo, hi = np.percentile(a[:, 0], 0.5), a[:, 0].max()
    bins = np.linspace(lo, hi + 1e-6, 40)  # g sits close to 1: zoom to the data
    axes[0].hist(a[a[:, 2] == 1, 0], bins=bins, alpha=0.6, density=True, label="OCR word read correctly", color="#4c8bd6")
    axes[0].hist(a[a[:, 2] == 0, 0], bins=bins, alpha=0.6, density=True, label="OCR word misread", color="#7a0019")
    axes[0].set_xlabel("gate value g"); axes[0].set_ylabel("density"); axes[0].legend()
    axes[0].set_title(f"{NAMES[v]}: g on real OCR words (Track B, seed 0)")
    bins = np.linspace(0, 1, 30)
    axes[1].hist(a[a[:, 2] == 1, 1], bins=bins, alpha=0.6, density=True, label="read correctly", color="#4c8bd6")
    axes[1].hist(a[a[:, 2] == 0, 1], bins=bins, alpha=0.6, density=True, label="misread", color="#7a0019")
    axes[1].set_xlabel("Tesseract confidence"); axes[1].set_title("Raw OCR confidence, same words"); axes[1].legend()
    fig.tight_layout(); fig.savefig(RES / f"fig_gate_vs_ocr_errors{suffix}.png", dpi=180); plt.close(fig)


def plot_risk_coverage(runs, variant="Full", suffix=""):
    if variant not in runs or runs[variant][0]["_raw"] is None:
        return
    rows = []
    for s in TRACK_A_CORRUPT + UNSEEN + TRACK_B:
        rows += runs[variant][0]["_raw"][s]["review_rows"]
    a = np.array(rows, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for col, name, c in ((1, "Review head (ours)", "#7a0019"), (2, "Mean OCR confidence", "#e8a33d"),
                         (3, "Classifier max-prob", "#5f6368")):
        cov, risk = risk_coverage(a[:, 0], a[:, col])
        ax.plot(cov, 100 * risk, label=name, color=c, lw=2)
    ax.axhline(100 * a[:, 0].mean(), ls=":", color="gray", lw=1, label="accept everything")
    ax.set_xlabel("Coverage (fraction of fields accepted without review)")
    ax.set_ylabel("Error rate among accepted fields (%)")
    ax.set_title(f"Risk–coverage, {NAMES[variant]} (corrupted suites, seed 0)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / f"fig_risk_coverage{suffix}.png", dpi=180); plt.close(fig)


def plot_ablation_bars(runs):
    groups = [("Clean", ["A:clean"]), ("Track A", TRACK_A_CORRUPT), ("Unseen combos", UNSEEN), ("Track B", TRACK_B)]
    vs = [v for v in ORDER if v in runs]
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.8 / len(vs)
    for i, v in enumerate(vs):
        vals = [ms([np.mean([metric(r, s) for s in suites]) for r in runs[v]]) for _, suites in groups]
        ax.bar(np.arange(len(groups)) + i * w, [m for m, _ in vals], w, yerr=[s for _, s in vals],
               label=NAMES[v], color=COLORS[v], capsize=2)
    ax.set_xticks(np.arange(len(groups)) + w * (len(vs) - 1) / 2)
    ax.set_xticklabels([g for g, _ in groups]); ax.set_ylabel("Entity F1")
    lo = min(min(np.mean([metric(r, s) for s in TRACK_B]) for r in runs[v]) for v in vs)
    ax.set_ylim(max(0, lo - 10), 100); ax.legend(ncol=4, fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(RES / "fig_ablation_bars.png", dpi=180); plt.close(fig)


def main():
    RES.mkdir(exist_ok=True)
    runs = load()
    if not runs:
        print("no finished runs"); return
    parts = ["# Results\n", f"Runs found: " + ", ".join(f"{v}×{len(runs[v])}" for v in ORDER if v in runs) + "\n"]
    for title, (h, r), name in (
        ("Main results (entity F1, mean ± std over seeds)", main_table(runs), "main"),
        ("Entity F1 per suite (mean over seeds)", suite_table(runs), "suites_entity_f1"),
        ("Field-value exact-match F1 per suite (vs clean CORD values)", suite_table(runs, "field_value_f1"), "suites_field_value_f1"),
        ("Review: fields pooled over corrupted suites (Full)", review_table(runs), "review"),
        ("Review: fields pooled over corrupted suites (Full-v2, post hoc)", review_table(runs, "Fullv2"), "review_v2"),
        ("Gate vs real OCR errors (Track B)", gate_table(runs), "gate"),
        ("Efficiency", efficiency_table(runs), "efficiency"),
        ("Industry comparison: field-value F1 vs CORD's official values (seed 0 for ours)", external_table(), "external"),
    ):
        if h:
            parts += [f"\n## {title}\n", md(h, r), ""]
            csv(RES / f"{name}.csv", h, r)
    (RES / "summary.md").write_text("\n".join(parts))
    plot_severity(runs); plot_gate(runs); plot_risk_coverage(runs); plot_ablation_bars(runs)
    plot_gate(runs, "Fullv2", "_v2"); plot_risk_coverage(runs, "Fullv2", "_v2"); plot_external()
    print((RES / "summary.md").read_text())


if __name__ == "__main__":
    main()
