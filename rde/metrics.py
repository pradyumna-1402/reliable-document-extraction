"""Scoring code shared by every model (identical for all variants)."""
from __future__ import annotations

from collections import Counter

import numpy as np


def spans(tags: list[str]) -> list[tuple[str, int, int]]:
    """conlleval-style entity spans (type, start, end_exclusive). An I- tag that
    does not continue an entity of the same type starts a new one."""
    out, cur = [], None
    for i, t in enumerate(tags + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
            if cur is not None:
                out.append((cur[0], cur[1], i))
                cur = None
            if t != "O":
                cur = (t[2:], i)
    return out


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def norm_text(s: str) -> str:
    return " ".join(s.split())


def norm_lenient(s: str) -> str:
    """Forgives formatting only: case, whitespace, thousands separators inside numbers."""
    import re
    s = re.sub(r"\s+", "", str(s).lower())
    return re.sub(r"(?<=\d)[.,](?=\d)", "", s)


def field_counts(pred_pairs, gold_pairs):
    """(tp_exact, tp_lenient, n_pred, n_gold) for multisets of (field type, value)."""
    ge = Counter((t, norm_text(v)) for t, v in gold_pairs)
    pe = Counter((t, norm_text(v)) for t, v in pred_pairs)
    gl = Counter((t, norm_lenient(v)) for t, v in gold_pairs)
    pl = Counter((t, norm_lenient(v)) for t, v in pred_pairs)
    return sum((ge & pe).values()), sum((gl & pl).values()), sum(pe.values()), sum(ge.values())


def receipt_fields(words, tags):
    """Predicted (type, value, word indices) for every entity span."""
    return [(t, norm_text(" ".join(words[s:e])), list(range(s, e))) for t, s, e in spans(tags)]


def evaluate_suite(items: list[dict]) -> dict:
    """items: one dict per receipt with words, gold_tags, pred_tags, gold_fields
    (clean CORD values), and per-word scores (conf, review, maxp, g)."""
    ent_tp = ent_pred = ent_gold = 0
    fv_tp = fv_pred = fv_gold = 0
    fl_tp = 0
    receipts_perfect = 0
    review_rows = []  # (error, review_score, conf_score, maxp_score)
    for it in items:
        g = set(spans(it["gold_tags"]))
        p = set(spans(it["pred_tags"]))
        ent_tp += len(g & p); ent_pred += len(p); ent_gold += len(g)

        gold_c = Counter((t, norm_text(v)) for t, v in it["gold_fields"])
        fields = receipt_fields(it["words"], it["pred_tags"])
        pred_c = Counter((t, v) for t, v, _ in fields)
        tp = sum((gold_c & pred_c).values())
        fv_tp += tp; fv_pred += sum(pred_c.values()); fv_gold += sum(gold_c.values())
        receipts_perfect += int(gold_c == pred_c)
        fl_tp += field_counts([(t, v) for t, v, _ in fields], it["gold_fields"])[1]

        remaining = Counter(gold_c)
        for t, v, idx in fields:
            ok = remaining[(t, v)] > 0
            if ok:
                remaining[(t, v)] -= 1
            review_rows.append((
                0 if ok else 1,
                max(it["review"][i] for i in idx),
                1.0 - float(np.mean([it["conf"][i] for i in idx])),
                1.0 - float(np.mean([it["maxp"][i] for i in idx])),
            ))
    ep, er, ef = prf(ent_tp, ent_pred, ent_gold)
    fp, fr, ff = prf(fv_tp, fv_pred, fv_gold)
    return dict(entity_f1=100 * ef, entity_p=100 * ep, entity_r=100 * er,
                field_value_f1=100 * ff, field_value_p=100 * fp, field_value_r=100 * fr,
                field_value_f1_lenient=100 * prf(fl_tp, fv_pred, fv_gold)[2],
                receipt_exact=100 * receipts_perfect / max(1, len(items)),
                n_fields_pred=len(review_rows), review_rows=review_rows)


def risk_coverage(errors: np.ndarray, scores: np.ndarray):
    """Accept fields in order of increasing review score. Returns coverage, risk arrays."""
    order = np.argsort(scores, kind="stable")
    e = errors[order]
    n = len(e)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(e) / np.arange(1, n + 1)
    return cov, risk


def review_summary(rows: list[tuple], coverages=(0.5, 0.7, 0.8, 0.9)) -> dict:
    if not rows:
        return {}
    a = np.array(rows, dtype=float)
    err = a[:, 0]
    out = {"n_fields": len(a), "base_error": float(err.mean())}
    names = {"review": 1, "conf": 2, "maxp": 3}
    for name, col in names.items():
        cov, risk = risk_coverage(err, a[:, col])
        d = {"aurc": float(risk.mean())}
        for c in coverages:
            k = max(0, int(np.ceil(c * len(cov))) - 1)
            d[f"risk@{int(c*100)}"] = float(risk[k])
        out[name] = d
    # coverage each scorer reaches at the error rate the confidence threshold has at 80% coverage
    target = out["conf"]["risk@80"]
    for name, col in names.items():
        cov, risk = risk_coverage(err, a[:, col])
        ok = np.where(risk <= target + 1e-12)[0]
        out[name]["coverage_at_conf_risk80"] = float(cov[ok.max()]) if len(ok) else 0.0
    return out


def auroc(pos_scores, neg_scores) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
