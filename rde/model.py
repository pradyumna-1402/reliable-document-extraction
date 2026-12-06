"""LayoutLMv3 token classifier with the project's additions.

Variants (see VARIANTS):
    B1   clean training, plain LayoutLMv3
    B2   + corruption augmentation (clean and corrupted copy, label loss on both)
    B3   B2 + confidence as a feature   (features projected and added to word embeddings)
    B4   B2 + fixed confidence masking  (words with conf < tau become <mask>)
    A1   B2 + learned reliability gate  (g in (0,1) scales each word's text embedding)
    A2   B2 + consistency loss          (clean vs corrupted predictions must agree)
    Full B2 + gate + consistency

Every variant also trains the review head. It reads *detached* features, so it
cannot change the tagger: tagging results are unaffected by it, and the review
score can be compared across variants.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import FEAT_DIM, MODEL_NAME

VARIANTS = {
    "B1":   dict(augment=False, gate=False, conf_feat=False, mask_tau=None, consistency=False),
    "B2":   dict(augment=True,  gate=False, conf_feat=False, mask_tau=None, consistency=False),
    "B3":   dict(augment=True,  gate=False, conf_feat=True,  mask_tau=None, consistency=False),
    "B4":   dict(augment=True,  gate=False, conf_feat=False, mask_tau=0.5,  consistency=False),
    "A1":   dict(augment=True,  gate=True,  conf_feat=False, mask_tau=None, consistency=False),
    "A2":   dict(augment=True,  gate=False, conf_feat=False, mask_tau=None, consistency=True),
    "Full": dict(augment=True,  gate=True,  conf_feat=False, mask_tau=None, consistency=True),
    # post-hoc follow-up (gate v2): interpolate towards a learned <unk> embedding and/or
    # supervise g with Track A's free labels; mode and weight are set by --gate_mode / --gate_sup_w
    "A1v2":   dict(augment=True, gate=True, conf_feat=False, mask_tau=None, consistency=False, gate_v2=True),
    "Fullv2": dict(augment=True, gate=True, conf_feat=False, mask_tau=None, consistency=True,  gate_v2=True),
}


class ReliabilityGate(nn.Module):
    """Small MLP: [OCR confidence, local image quality] -> g in (0, 1)."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = 16, init_bias: float = 3.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.constant_(self.net[2].bias, init_bias)  # g ~ 0.95 at start: pretrained behaviour kept

    def forward(self, feats):
        return torch.sigmoid(self.net(feats)).squeeze(-1)


class RobustLayoutLMv3(nn.Module):
    def __init__(self, num_labels: int, gate=False, conf_feat=False, mask_tau=None, gate_mode="scale", **_):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(MODEL_NAME)
        cfg = self.backbone.config
        self.pad_id = cfg.pad_token_id
        self.mask_id = 50264  # RoBERTa <mask>
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)
        self.classifier = nn.Linear(cfg.hidden_size, num_labels)
        self.gate = ReliabilityGate() if gate else None
        self.gate_mode = gate_mode
        self.unk = None
        if gate and gate_mode == "interp":
            # learned "unknown word" vector, initialised at the <mask> embedding
            self.unk = nn.Parameter(self.backbone.embeddings.word_embeddings.weight[self.mask_id].detach().clone())
        self.conf_proj = None
        if conf_feat:
            self.conf_proj = nn.Linear(FEAT_DIM, cfg.hidden_size)
            nn.init.zeros_(self.conf_proj.weight); nn.init.zeros_(self.conf_proj.bias)
        self.mask_tau = mask_tau
        # review head: detached hidden state + gate features + classifier uncertainty
        self.review = nn.Sequential(nn.Linear(cfg.hidden_size + FEAT_DIM + 2, 256), nn.GELU(), nn.Linear(256, 1))

    def added_parameters(self) -> dict:
        def count(m):
            return 0 if m is None else sum(p.numel() for p in m.parameters())
        return dict(gate=count(self.gate) + (0 if self.unk is None else self.unk.numel()),
                    conf_proj=count(self.conf_proj), review=count(self.review),
                    backbone=count(self.backbone), classifier=count(self.classifier))

    def forward(self, input_ids, attention_mask, bbox, pixel_values, feats, word_index, **_):
        is_word = word_index >= 0
        if self.mask_tau is not None:
            low = is_word & (feats[..., 0] < self.mask_tau)
            input_ids = torch.where(low, torch.full_like(input_ids, self.mask_id), input_ids)

        emb_layer = self.backbone.embeddings
        word_emb = emb_layer.word_embeddings(input_ids)
        g = None
        if self.gate is not None:
            with torch.autocast(device_type=feats.device.type, enabled=False):
                g = self.gate(feats.float())  # fp32: bf16 is too coarse for g near 1
            g = torch.where(is_word, g, torch.ones_like(g))
            if self.unk is not None:  # g = 1: OCR text as is; g = 0: "unknown word"
                word_emb = g.unsqueeze(-1) * word_emb + (1 - g).unsqueeze(-1) * self.unk
            else:
                word_emb = word_emb * g.unsqueeze(-1)  # gate scales the text only
        if self.conf_proj is not None:
            word_emb = word_emb + self.conf_proj(feats) * is_word.unsqueeze(-1)
        # same position ids LayoutLMv3 would compute from input_ids (padding-aware)
        position_ids = emb_layer.create_position_ids_from_input_ids(input_ids, self.pad_id)

        out = self.backbone(inputs_embeds=word_emb, attention_mask=attention_mask, bbox=bbox,
                            pixel_values=pixel_values, position_ids=position_ids)
        h = out.last_hidden_state[:, : input_ids.shape[1]]
        logits = self.classifier(self.dropout(h))

        p = logits.detach().softmax(-1)
        maxp = p.max(-1).values
        ent = -(p * p.clamp_min(1e-9).log()).sum(-1)
        review_in = torch.cat([h.detach(), feats, maxp.unsqueeze(-1), ent.unsqueeze(-1)], -1)
        review_logit = self.review(review_in).squeeze(-1)
        return dict(logits=logits, g=g, review_logit=review_logit)


def consistency_loss(logits_clean, logits_corr, pair_idx, pair_mask):
    """Symmetric KL between label distributions of matched words, fixed shapes.

    logits_*  : (n, L, C) for the clean and corrupted copies of n receipts
    pair_idx  : (n, L) for each corrupted token, the position of its clean partner
    pair_mask : (n, L) True where the corrupted token is a matched first sub-token
    """
    C = logits_clean.shape[-1]
    lc = logits_clean.float().log_softmax(-1).gather(1, pair_idx.unsqueeze(-1).expand(-1, -1, C))
    lr = logits_corr.float().log_softmax(-1)
    kl = 0.5 * ((lc.exp() * (lc - lr)).sum(-1) + (lr.exp() * (lr - lc)).sum(-1))
    m = pair_mask.float()
    return (kl * m).sum() / m.sum().clamp_min(1.0)
