"""Values-only field comparison (CORD's official gt_parse definition).

CORD's word labels cover a field's key words too ("TOTAL 91000" -> total.total_price),
but the official parse that OCR-free systems such as Donut output holds values only
("91000"). To compare our tagger with those systems, we strip key words from our
predicted fields using a key vocabulary learned from the TRAINING split only:
tokens that are keys in >= 90% of their training occurrences (at least 3 times)
and contain no digit.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .cord_data import PROJECT_ROOT, iter_cord
from .external import flatten_parse

KEY_VOCAB_FILE = PROJECT_ROOT / "data" / "key_vocab.json"


def _tok(w: str) -> str:
    return re.sub(r"[^\w%$]", "", w.lower())


def build_key_vocab(min_count=3, min_ratio=0.9) -> list[str]:
    key, val = Counter(), Counter()
    for r in iter_cord("train"):
        for w, k in zip(r["words"], r["is_key"]):
            t = _tok(w)
            if t:
                (key if k else val)[t] += 1
    vocab = sorted(t for t, c in key.items()
                   if c >= min_count and c / (c + val[t]) >= min_ratio and not re.search(r"\d", t))
    KEY_VOCAB_FILE.write_text(json.dumps(vocab, indent=0))
    return vocab


def load_key_vocab() -> set[str]:
    if not KEY_VOCAB_FILE.exists():
        build_key_vocab()
    return set(json.loads(KEY_VOCAB_FILE.read_text()))


def strip_keys(value: str, vocab: set[str]) -> str:
    kept = [w for w in value.split() if _tok(w) not in vocab and _tok(w) != ""]
    # drop leading punctuation-only leftovers such as ':' or '('
    return " ".join(kept).strip(" :")


def official_gold(rec: dict) -> list[tuple[str, str]]:
    return flatten_parse(rec["gt_parse"])
