"""Industry-standard comparison systems that read the receipt photo directly.

    donut : naver-clova-ix/donut-base-finetuned-cord-v2 (OCR-free, fine-tuned on CORD-v2 train)
    qwen  : Qwen/Qwen2.5-VL-7B-Instruct, zero-shot with one formatting example

Both produce CORD's nested parse ({"menu": [{"nm": ..., "price": ...}], "total": {...}}),
which flatten_parse turns into the same (field type, value) pairs our models are scored on.
"""
from __future__ import annotations

import json
import re

import torch


def flatten_parse(obj, prefix="") -> list[tuple[str, str]]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten_parse(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for v in obj:
            out += flatten_parse(v, prefix)
    elif obj is not None and str(obj).strip() and prefix:
        out.append((prefix, str(obj).strip()))
    return out


def parse_json_text(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None


class Donut:
    name = "Donut (CORD-v2 fine-tuned, OCR-free)"
    hf_id = "naver-clova-ix/donut-base-finetuned-cord-v2"

    def __init__(self, device):
        from transformers import DonutProcessor, VisionEncoderDecoderModel
        self.proc = DonutProcessor.from_pretrained(self.hf_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.hf_id).to(device).eval()
        self.device = device
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, image):
        tok = self.proc.tokenizer
        pv = self.proc(image.convert("RGB"), return_tensors="pt").pixel_values.to(self.device)
        dec = tok("<s_cord-v2>", add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        out = self.model.generate(pv, decoder_input_ids=dec, max_length=self.model.decoder.config.max_position_embeddings,
                                  pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
                                  bad_words_ids=[[tok.unk_token_id]], return_dict_in_generate=True)
        seq = self.proc.batch_decode(out.sequences)[0]
        seq = seq.replace(tok.eos_token, "").replace(tok.pad_token, "")
        seq = re.sub(r"<.*?>", "", seq, count=1).strip()
        parse = self.proc.token2json(seq)
        return parse, seq


SCHEMA = """{"menu": [{"nm": "", "num": "", "unitprice": "", "cnt": "", "discountprice": "", "price": "",
           "itemsubtotal": "", "vatyn": "", "etc": "",
           "sub": [{"nm": "", "unitprice": "", "cnt": "", "price": "", "etc": ""}]}],
 "void_menu": [{"nm": "", "price": ""}],
 "sub_total": {"subtotal_price": "", "discount_price": "", "service_price": "", "othersvc_price": "",
               "tax_price": "", "etc": ""},
 "total": {"total_price": "", "total_etc": "", "cashprice": "", "changeprice": "", "creditcardprice": "",
           "emoneyprice": "", "menutype_cnt": "", "menuqty_cnt": ""}}"""


class QwenVL:
    name = "Qwen2.5-VL-7B-Instruct (zero-shot VLM)"
    hf_id = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(self, device, example_parse: dict):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(self.hf_id, use_fast=False,
                                                  min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.hf_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.params = sum(p.numel() for p in self.model.parameters())
        self.prompt = (
            "Extract the fields of this receipt as JSON using exactly this structure (CORD format):\n"
            f"{SCHEMA}\n"
            "Rules: copy every value exactly as printed on the receipt (same spelling, digits and separators, "
            "e.g. '75,000'; quantities as printed, e.g. '1 x' or '2'); one menu entry per purchased item; "
            "omit keys that do not appear on the receipt; do not compute or invent values; "
            "ignore the store name, address, date and footer. Output only the JSON.\n"
            f"Example output for a different receipt:\n{json.dumps(example_parse, ensure_ascii=False)}")

    @torch.no_grad()
    def __call__(self, image):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        gen = self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_json_text(gen) or {}, gen
