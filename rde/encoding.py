"""Turn word-level receipts into LayoutLMv3 inputs.

Per-word gate features (FEAT_DIM = 4): [OCR confidence, sharpness, contrast, darkness].
Every sub-word token carries its word's features; special/pad tokens carry
FEAT_SPECIAL and word_index = -1. Labels are put on the first sub-token only.
"""
from __future__ import annotations

import torch

from .cord_data import LABEL2ID
from .quality import DEFAULT_QUALITY

FEAT_DIM = 4
FEAT_SPECIAL = [1.0, 0.0, 0.0, 0.0]
MODEL_NAME = "microsoft/layoutlmv3-base"
# Fixed text length. Apple-GPU (MPS) memory grows with every new tensor shape, so
# every batch is padded to exactly SEQ_LEN tokens (95% of CORD receipts fit; longer
# ones are truncated in training and split into chunks at evaluation).
SEQ_LEN = 128


def normalize_box(b, W, H):
    x0 = int(max(0, min(1000, 1000 * b[0] / W)))
    y0 = int(max(0, min(1000, 1000 * b[1] / H)))
    x1 = int(max(0, min(1000, 1000 * b[2] / W)))
    y1 = int(max(0, min(1000, 1000 * b[3] / H)))
    return [x0, y0, max(x0, x1), max(y0, y1)]


class Encoder:
    def __init__(self, max_len: int = SEQ_LEN):
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, apply_ocr=False)
        self.tok = self.processor.tokenizer
        self.max_len = max_len

    def pixels(self, image) -> torch.Tensor:
        return self.processor.image_processor(image.convert("RGB"), return_tensors="pt")["pixel_values"][0]

    def encode(self, words, boxes, W, H, tags=None, conf=None, quality=None) -> dict:
        n = len(words)
        if n == 0:  # OCR found nothing in scope: one placeholder token
            words, boxes, tags = ["."], [[0, 0, 1, 1]], (["O"] if tags is not None else None)
            conf, quality, n = [0.0], [DEFAULT_QUALITY], 1
            empty = True
        else:
            empty = False
        nb = [normalize_box(b, W, H) for b in boxes]
        labels = [LABEL2ID.get(t, 0) for t in tags] if tags is not None else None
        enc = self.tok(words, boxes=nb, word_labels=labels, truncation=True,
                       max_length=self.max_len, return_attention_mask=True)
        wid = enc.word_ids()
        conf = conf if conf is not None else [1.0] * n
        quality = quality if quality is not None else [DEFAULT_QUALITY] * n
        feats, word_index, first = [], [], []
        prev = None
        for w in wid:
            if w is None:
                feats.append(FEAT_SPECIAL); word_index.append(-1); first.append(False)
            else:
                feats.append([float(conf[w])] + [float(q) for q in quality[w]])
                word_index.append(w); first.append(w != prev)
            prev = w
        out = dict(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], bbox=enc["bbox"],
                   feats=feats, word_index=word_index, first=first, n_words=0 if empty else n)
        if labels is not None:
            out["labels"] = enc["labels"]
        return out

    def encode_chunks(self, words, boxes, W, H, tags=None, conf=None, quality=None):
        """Split a receipt into consecutive word chunks that each fit in max_len tokens.
        Returns [(word_offset, enc)], where enc's word indices are local to the chunk."""
        n = len(words)
        if n == 0:
            return [(0, self.encode(words, boxes, W, H, tags, conf, quality))]
        counts = [len(self.tok.tokenize(" " + w)) or 1 for w in words]
        budget = self.max_len - 2
        chunks, start, used = [], 0, 0
        for i, c in enumerate(counts):
            if used + c > budget and i > start:
                chunks.append((start, i)); start, used = i, 0
            used += c
        chunks.append((start, n))
        def cut(x, a, b):
            return None if x is None else list(x[a:b])
        return [(a, self.encode(words[a:b], boxes[a:b], W, H, cut(tags, a, b), cut(conf, a, b), cut(quality, a, b)))
                for a, b in chunks]


def collate(encs: list[dict], pixels: list[torch.Tensor], pad_id: int, pad_to: int = SEQ_LEN,
            batch_to: int | None = None) -> dict:
    """Pad to exactly `pad_to` tokens and (optionally) `batch_to` rows, so the GPU sees one shape."""
    L = max(pad_to, max(len(e["input_ids"]) for e in encs))
    if batch_to is not None and len(encs) < batch_to:
        k = batch_to - len(encs)
        encs = list(encs) + [encs[-1]] * k
        pixels = list(pixels) + [pixels[-1]] * k
    B = len(encs)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    bbox = torch.zeros((B, L, 4), dtype=torch.long)
    feats = torch.tensor(FEAT_SPECIAL).repeat(B, L, 1)
    widx = torch.full((B, L), -1, dtype=torch.long)
    first = torch.zeros((B, L), dtype=torch.bool)
    labels = torch.full((B, L), -100, dtype=torch.long)
    text_err = torch.zeros((B, L), dtype=torch.bool)
    for i, e in enumerate(encs):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        att[i, :n] = torch.tensor(e["attention_mask"])
        bbox[i, :n] = torch.tensor(e["bbox"])
        feats[i, :n] = torch.tensor(e["feats"], dtype=torch.float)
        widx[i, :n] = torch.tensor(e["word_index"])
        first[i, :n] = torch.tensor(e["first"])
        if "labels" in e:
            labels[i, :n] = torch.tensor(e["labels"])
        if "text_err_words" in e:
            bad = e["text_err_words"]
            text_err[i, :n] = torch.tensor([w in bad for w in e["word_index"]])
    return dict(input_ids=ids, attention_mask=att, bbox=bbox, feats=feats, word_index=widx,
                first=first, labels=labels, text_err=text_err, pixel_values=torch.stack(pixels).float())
