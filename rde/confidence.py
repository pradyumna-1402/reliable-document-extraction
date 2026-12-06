"""OCR confidence for Track A.

CORD has no OCR confidence, and inventing one (e.g. "0.3 for every corrupted
word") would let a model cheat. Instead we fit two empirical pools from real
Tesseract output on the *training* split (Track B alignment): confidences of
OCR words that were read correctly and of words that were misread. Track A then
samples a correct word's confidence from the first pool and a corrupted word's
from the second, so the signal is exactly as noisy as real OCR.
"""
from __future__ import annotations

import json
import random
from pathlib import Path


class ConfidenceModel:
    def __init__(self, correct: list[float], wrong: list[float]):
        self.correct = sorted(correct)
        self.wrong = sorted(wrong)

    def sample(self, is_correct: bool, rng: random.Random) -> float:
        pool = self.correct if is_correct else self.wrong
        return float(pool[rng.randrange(len(pool))])

    def save(self, path):
        Path(path).write_text(json.dumps({"correct": self.correct, "wrong": self.wrong}))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["correct"], d["wrong"])

    @classmethod
    def from_track_b(cls, records: list[dict]):
        correct, wrong = [], []
        for r in records:
            for c, ok in zip(r["conf"], r["ocr_correct"]):
                if ok is None:
                    continue
                (correct if ok else wrong).append(round(c, 4))
        return cls(correct, wrong)

    def summary(self) -> dict:
        def mean(x):
            return sum(x) / max(1, len(x))
        return dict(n_correct=len(self.correct), n_wrong=len(self.wrong),
                    mean_correct=mean(self.correct), mean_wrong=mean(self.wrong))
