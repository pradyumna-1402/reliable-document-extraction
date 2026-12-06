"""Runtime data: cached image tensors, paired training samples, evaluation suites."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image

from .confidence import ConfidenceModel
from .cord_data import PROJECT_ROOT, gold_fields, iter_cord
from .corruptions import corrupt, sample_training_corruption
from .encoding import Encoder
from .quality import all_word_quality, gray_array

DATA = PROJECT_ROOT / "data"
CACHE = DATA / "cache"


class ReceiptStore:
    """Clean CORD receipts of one split with cached pixel tensors and grayscale maps."""

    def __init__(self, split: str, encoder: Encoder):
        self.split = split
        CACHE.mkdir(parents=True, exist_ok=True)
        pfile = CACHE / f"pixels_{split}.pt"
        cached = torch.load(pfile) if pfile.exists() else None
        self.refs, self.pixels, self.gray, self.quality = [], {}, {}, {}
        for r in iter_cord(split):
            rid = r["id"]
            img = r.pop("image")
            self.pixels[rid] = cached[rid] if cached is not None else encoder.pixels(img).half()
            self.gray[rid] = gray_array(img)          # uint8, half resolution
            self.quality[rid] = all_word_quality(self.gray[rid], r["boxes"])
            r["gold_fields"] = gold_fields(r)
            self.refs.append(r)
            del img
        if cached is None:
            torch.save(self.pixels, pfile)
        self.by_id = {r["id"]: r for r in self.refs}


def first_token_positions(enc: dict) -> dict[int, int]:
    """word index -> position of its first sub-token."""
    return {w: t for t, (w, f) in enumerate(zip(enc["word_index"], enc["first"])) if f}


class PairedSampler:
    """Builds training batches. Each receipt gives a clean copy and (if augment)
    a Track A corrupted copy, plus the matched word pairs for the consistency loss."""

    def __init__(self, store: ReceiptStore, encoder: Encoder, conf_model: ConfidenceModel,
                 augment: bool, seed: int):
        self.store, self.enc, self.cm, self.augment = store, encoder, conf_model, augment
        self.rng = random.Random(seed)
        self.order: list[int] = []

    def _next_ref(self):
        if not self.order:
            self.order = list(range(len(self.store.refs)))
            self.rng.shuffle(self.order)
        return self.store.refs[self.order.pop()]

    def sample(self):
        ref = self._next_ref()
        rid = ref["id"]
        conf = [self.cm.sample(True, self.rng) for _ in ref["words"]]
        clean = self.enc.encode(ref["words"], ref["boxes"], ref["W"], ref["H"], ref["tags"],
                                conf, self.store.quality[rid])
        pix = self.store.pixels[rid]
        if not self.augment:
            return clean, None, pix, None
        c = corrupt(ref, sample_training_corruption(self.rng), self.rng)
        cconf = [conf[s] if not e else self.cm.sample(False, self.rng) for s, e in zip(c["src"], c["char_err"])]
        moved = any(c["boxes"][j] != ref["boxes"][s] for j, s in enumerate(c["src"]))
        cqual = (all_word_quality(self.store.gray[rid], c["boxes"]) if moved
                 else [self.store.quality[rid][s] for s in c["src"]])
        corr = self.enc.encode(c["words"], c["boxes"], ref["W"], ref["H"], c["tags"], cconf, cqual)
        corr["text_err_words"] = {j for j, e in enumerate(c["char_err"]) if e}
        # matched words: present in both copies and keeping the same BIO label
        fc, fr = first_token_positions(clean), first_token_positions(corr)
        pairs = [(fc[s], fr[j]) for j, s in enumerate(c["src"])
                 if c["tags"][j] == ref["tags"][s] and s in fc and j in fr]
        return clean, corr, pix, pairs


# ---------------------------------------------------------------- evaluation suites

def track_a_suites(split: str, store: ReceiptStore) -> dict[str, list[dict]]:
    raw = json.loads((DATA / "trackA" / f"{split}.json").read_text())
    suites = {}
    for name, recs in raw.items():
        out = []
        for r in recs:
            ref = store.by_id[r["ref_id"]]
            moved = any(r["boxes"][j] != ref["boxes"][s] for j, s in enumerate(r["src"]))
            qual = (all_word_quality(store.gray[ref["id"]], r["boxes"]) if moved
                    else [store.quality[ref["id"]][s] for s in r["src"]])
            out.append(dict(id=r["id"], words=r["words"], boxes=r["boxes"], tags=r["tags"],
                            conf=r["conf"], quality=qual, W=ref["W"], H=ref["H"],
                            pixels=store.pixels[ref["id"]], gold_fields=ref["gold_fields"],
                            ocr_correct=[not e for e in r["char_err"]]))
        suites[f"A:{name}"] = out
    return suites


def track_b_suites(split: str, store: ReceiptStore, encoder: Encoder,
                   levels=("clean", "low", "medium", "high"), root: str = "trackB",
                   prefix: str = "B") -> dict[str, list[dict]]:
    """root='trackB' (Tesseract) or 'trackB_doctr' (docTR on the same degraded photos)."""
    suites = {}
    for level in levels:
        f = DATA / root / f"{split}_{level}.json"
        if not f.exists():
            continue
        cfile = CACHE / f"pixels_trackB_{split}_{level}.pt"  # same photos for both OCR engines
        cached = torch.load(cfile) if cfile.exists() else {}
        out = []
        for r in json.loads(f.read_text())["records"]:
            ref = store.by_id[r["ref_id"]]
            img = Image.open(PROJECT_ROOT / r["image_path"]).convert("RGB")
            if r["id"] not in cached:
                cached[r["id"]] = encoder.pixels(img).half()
            gray = gray_array(img)
            out.append(dict(id=r["id"], words=r["words"], boxes=r["boxes"], tags=r["tags"],
                            conf=r["conf"], quality=all_word_quality(gray, r["boxes"]),
                            W=ref["W"], H=ref["H"], pixels=cached[r["id"]],
                            gold_fields=ref["gold_fields"], ocr_correct=r["ocr_correct"]))
        if not cfile.exists():
            torch.save(cached, cfile)
        suites[f"{prefix}:{level}"] = out
    return suites
