# Reliable Document Extraction under OCR Errors

CSCE 625 (Texas A&M, Fall 2026) major project: Hari Krishna Shivanathri ([harikrishna-TAMU](https://github.com/harikrishna-TAMU)), Pradyumna Yerabati Venkata ([pradyumna-1402](https://github.com/pradyumna-1402)), Soumyadip Sarkar ([soumyadipsarkar2](https://github.com/soumyadipsarkar2)).

Final report: [report/Final Report.pdf](report/Final%20Report.pdf) (LaTeX source: `report/Final_Report.tex`, build with `tectonic Final_Report.tex`).

We label CORD receipt fields with LayoutLMv3-base when the OCR input is wrong, and add:

1. **Learned reliability gate.** A 97-parameter MLP maps [OCR confidence, local sharpness, contrast, darkness] to g ∈ (0, 1). g scales each word's *text* embedding. Position, layout and image patches are not gated.
2. **Consistency loss.** During training each receipt is seen clean and corrupted, through one model with shared weights. Symmetric KL makes the two label distributions agree on matched words (words present in both copies that keep the same BIO label). Weight λ.
3. **Review head.** A small MLP on *detached* features predicts whether a word's extracted value is wrong. The field score is the max over the field's words. Because the features are detached, the head cannot change the tagger.

## Layout

```
prepare_data.py      build the Corrupted-CORD benchmark (Track A + Track B, audit, confidence pools)
train.py             train one variant/seed, select on validation, test on all suites
run_experiments.py   tuning sweep + 7 variants × 3 seeds (resumable)
analyze.py           tables (results/*.md, *.csv) and figures (results/fig_*.png)
measure_ocr.py       OCR latency for the efficiency table
demo.py              Gradio demo: upload a receipt, fields with uncertain ones highlighted
rde/
  cord_data.py       CORD-v2 loading, 30 field types, BIO tags, reading order
  corruptions.py     Track A: character swaps, missing words, shifted boxes/order × 3 severities
  track_b.py         Track B: photo degradation, Tesseract OCR, OCR-to-label alignment
  confidence.py      empirical OCR-confidence pools (correct vs misread words) for Track A
  quality.py         local image quality per word box
  encoding.py        words → LayoutLMv3 tokens, boxes, per-token gate features
  model.py           RobustLayoutLMv3 + the 7 variants + consistency loss
  metrics.py         entity F1, field-value exact match, risk–coverage, AUROC
  evaluation.py      prediction, suite scoring, gate analysis, latency
```

## Running

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
brew install tesseract
.venv/bin/python prepare_data.py                        # ~5 min
.venv/bin/python run_experiments.py                     # tuning + 21 runs (~18 h on an M5 laptop)
.venv/bin/python analyze.py
.venv/bin/python demo.py --ckpt runs/Full_s0/best.pt
```

A single run: `.venv/bin/python train.py --variant Full --seed 0`.

## Models compared

| ID | Training data | Addition |
|---|---|---|
| B1 | clean | – |
| B2 | clean + corrupted copy | – |
| B3 | same as B2 | confidence + quality projected and added to word embeddings |
| B4 | same as B2 | words with confidence < τ replaced by `<mask>` (train and test) |
| A1 | same as B2 | learned gate |
| A2 | same as B2 | consistency loss |
| Full | same as B2 | gate + consistency |

Every variant gets the same splits, the same corruption sampler, the same number of sequences per step, and a 3-value tuning sweep of its one extra knob (λ for A2/Full, τ for B4, the gate/projection learning rate for A1/B3).

## Benchmark

- **Splits.** The official CORD-v2 splits (800/100/100). Every corrupted variant stays in its source receipt's split.
- **Track A** (controlled). Character swaps (10/25/45% of words), missing words (5/12/25%), and shifted boxes plus reading-order swaps (15/30/50% of words, jitter of 0.3/0.6/1.0 × box height). Training applies **one** error type per receipt. The test adds **unseen combinations**: all three types at once, at medium and at high severity. Track A confidence is **sampled from real Tesseract confidences**, from separate pools for correctly read and misread words (train split), so there is no synthetic-confidence shortcut.
- **Track B** (real OCR). Each photo is degraded at four levels (blur, rotation, contrast loss, noise, down-sampling, JPEG), then read by Tesseract 5.5 (`--psm 6`). OCR words are aligned to the reference labels by box overlap, after applying the same rotation to the reference boxes. The alignment audit is in `data/trackB/audit.json`, with overlays in `data/trackB/audit_*.png`.

## Metrics

- **Entity F1.** Word-level BIO spans against the (propagated / aligned) gold tags.
- **Field-value F1.** Exact match of (field type, text) against the **clean CORD values**. This is end-to-end: a correctly labelled but misread field counts as wrong.
- **Robustness.** Per type and severity, worst condition, clean-to-corrupted drop, unseen combinations, Track B.
- **Review.** Risk–coverage over predicted fields, AURC, error at 80/90% coverage, and coverage at the error rate a confidence threshold reaches at 80% coverage. Compared against mean OCR confidence and classifier max-probability.
- **Efficiency.** Added parameters, model latency per receipt (batch 1), OCR latency, training time, peak GPU memory.

## Deviations from the mid-project plan (and why)

- **Compute.** Training runs on an Apple M5 laptop GPU (16 GB unified memory), not a CUDA GPU.
  - Batch is 16 sequences per optimizer step (2 × 8 micro-batches) for 1,000 steps, not 64. That is about 20 epochs of CORD-train.
  - bf16 autocast is used. The gate runs in fp32.
  - Text is padded to a fixed 128 tokens, because MPS memory grows with every new tensor shape. 95% of receipts fit. Longer ones are truncated in training and split into chunks at test time, so every word is scored.
- **Word-level boxes.** The paper uses segment-level (line) boxes. Those come from gold annotations and are not available from real OCR. We use word boxes everywhere, so clean F1 is below the paper's 96.56.
- **Review target.** The target is "the word's extracted value is wrong" (wrong label **or** misread text), not only a wrong label, because a field with a misread value also needs a human check.
- **Track B scope.** CORD-v2 only annotates menu/total regions. OCR words outside every annotated line (store name, address, footer) are dropped and counted in the audit.

## Post-hoc follow-up: gate v2

In the main study the learned gate barely moved: g ≈ 0.99 for misread words and 1.00 for correct ones. It ranked errors as well as raw confidence (AUROC 0.86–0.89) but hardly down-weighted any text. We therefore tried two changes, tuned on validation only (`results/tuning_v2.json`). Both are labelled post hoc everywhere:

- `--gate_mode interp`: g · e + (1 − g) · e_unk, with a learned "unknown" vector.
- `--gate_sup_w μ`: BCE on g, with target 1 for correctly read words and 0 for words Track A corrupted. These labels come free with the augmentation, and their confidences come from real OCR pools.

Validation picked scaling with μ = 0.1. Results, 3 seeds each:

- **Full-v2.** The gate now separates misread (g ≈ 0.86) from correct (g ≈ 0.96) real-OCR words. Accuracy is about the same as Full: +0.26 Track A average (3/3 seeds), +0.04 on unseen combinations, +0.24 on Track B.
- **A1-v2** (supervised gate without consistency) is worse than A1 on every group, in all seeds. Down-weighting text helps only together with the consistency objective.

Run with `run_experiments.py --stage v2tune|v2main` (see `grace/job.slurm`).

## Running on TAMU HPRC Grace

`grace/env.sh` loads `GCC/13.3.0 OpenMPI/5.0.3 PyTorch/2.9.1-CUDA-12.6.0 Transformers/4.55.0 Arrow/17.0.0` and uses the module's Python. `grace/setup.sh` runs once on a login node: it downloads LayoutLMv3 and CORD and builds the caches. `grace/job.slurm` runs one experiment per A100 array task. One 1,000-step run takes about 2 minutes on an A100 (0.13 s/step), against about 40 minutes on the M5 laptop.

## Comparison with industry-standard systems

Every system sees the same 100 test photos at four degradation levels and is scored by the same code. The metric is field-value F1 against **CORD's official values-only parse** (`gt_parse`).

- `bench_external.py --system donut`: `naver-clova-ix/donut-base-finetuned-cord-v2`. OCR-free, fine-tuned on CORD-v2 train. It scores 83.4 on clean photos, matching its published result.
- `bench_external.py --system qwen`: `Qwen/Qwen2.5-VL-7B-Instruct`, zero-shot, with CORD's schema and one formatting example.
- `rescore_ours.py --ocr tesseract|doctr`: our seed-0 checkpoints on Tesseract words or on **docTR** words. docTR (Mindee, DBNet + CRNN) is a strong open-source OCR that stands in for production OCR. `build_trackb_doctr.py` runs it on the same degraded photos.

CORD's word labels include each field's key words ("TOTAL 91000"), while the official parse holds values only ("91000"). Our predicted fields therefore have key words removed, using a vocabulary learned from the training split only (`rde/values.py`, `data/key_vocab.json`). The "ceiling" rows apply the same stripping to *gold* tags, which shows the best this post-processing allows on each OCR engine's words.

Summary (seed 0): with docTR our pipeline reaches 78 F1 on clean photos (ceiling 81; Donut 83.4) and 67 on average over the four levels (Donut 76.5; Qwen zero-shot 40). With Tesseract it reaches only 26 on average, because Tesseract caps it at 30. The tagger itself is not the bottleneck: with gold OCR text it scores 87.7, above Donut on clean photos. On docTR words at high degradation, robustness training raises entity F1 from 74.4 (B1) to 78.8 (Full-v2).

## Significance check

`bootstrap_ci.py` re-predicts the test suites with the local seed-0 checkpoints (B1, B2, A2, Full, Full-v2), stores per-receipt entity counts in `results/per_receipt_seed0.json`, and reports paired bootstrap 95% intervals over the 100 test receipts in `results/bootstrap_ci.json`. Only the augmentation effect (B2 − B1) is clearly significant; the 0.5–2 F1 gains of the consistency loss and gate repeat across seeds but their intervals include zero.

## Data and pretrained models (download sources)

The data and models are not stored in this repository. The code downloads them from these sources:

| What | Source | License | Used by |
|---|---|---|---|
| CORD-v2 receipts (800/100/100 split) | https://huggingface.co/datasets/naver-clova-ix/cord-v2 (original release: https://github.com/clovaai/cord) | CC BY 4.0 | `rde/cord_data.py`, `prepare_data.py` |
| LayoutLMv3-base (our backbone) | https://huggingface.co/microsoft/layoutlmv3-base | CC BY-NC-SA 4.0 | `rde/encoding.py`, `rde/model.py` |
| Donut fine-tuned on CORD-v2 | https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2 | MIT | `bench_external.py` |
| Qwen2.5-VL-7B-Instruct | https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct | Apache 2.0 | `bench_external.py` |
| docTR OCR (db_resnet50 + crnn_vgg16_bn) | https://github.com/mindee/doctr | Apache 2.0 | `build_trackb_doctr.py` |
| Tesseract OCR 5.5 | https://github.com/tesseract-ocr/tesseract | Apache 2.0 | `prepare_data.py` (Track B) |

`prepare_data.py` rebuilds the whole Corrupted-CORD benchmark (Track A, Track B, alignment audit and confidence pools) from CORD-v2. LayoutLMv3's license is non-commercial, so models trained here inherit that restriction.

## What is not in the repository

CORD itself (downloaded from Hugging Face by `prepare_data.py`), the generated Track A/B data and degraded photos, model checkpoints (~250 MB each) and per-run raw predictions. `runs/*/test_metrics.json` holds every run's test scores, so `analyze.py` rebuilds the main tables; the review and gate tables also need the raw predictions written by `train.py`.
