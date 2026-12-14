"""Loading a local vision-language model (+ optional LoRA adapter) and asking it one question.

Works with any transformers `AutoModelForImageTextToText` model whose chat template takes interleaved
{"type": "image"} / {"type": "text"} items: Qwen3-VL, Qwen3.5 / Qwen3.8, Qwen4, Gemma 3 / Gemma 4, ...
Offline: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set by the caller, every load uses local_files_only=True.
"""
from __future__ import annotations

import json
from pathlib import Path


def template_kwargs(processor):
    """enable_thinking=False only for chat templates that read it (Qwen3.5+ / Qwen3 thinking models). Others would
    get it forwarded to processor.__call__ and warn on every call."""
    tpl = getattr(processor, "chat_template", None)
    text = json.dumps(tpl) if isinstance(tpl, dict) else str(tpl or "")
    return {"enable_thinking": False} if "enable_thinking" in text else {}


def load(model_dir, adapter_dir=None, load_4bit=False, train=False):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model_dir = Path(model_dir).expanduser().resolve()
    if not (model_dir / "config.json").is_file():
        raise SystemExit(f"모델 폴더에 config.json 이 없습니다: {model_dir}")
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    args = {"local_files_only": True, "dtype": torch.bfloat16}
    if torch.cuda.is_available():
        args["device_map"] = {"": 0} if train else "auto"
    if "quantization_config" in cfg:  # already quantized (GPTQ/AWQ/FP8): keep the stored format
        args["dtype"] = "auto"
    elif load_4bit:
        from transformers import BitsAndBytesConfig
        args["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, **args)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=train)
    if not train:
        model.eval()
    return model, processor


def encode(processor, msgs, generation=True):
    return processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=generation, return_dict=True,
                                         return_tensors="pt", **template_kwargs(processor))


def generate(model, processor, msgs, max_new_tokens=256):
    import torch
    inputs = encode(processor, msgs).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def answer_suffix(processor, msgs_prompt, msgs_full):
    """The exact text the chat template puts after the generation prompt for the assistant's answer (answer + end of
    turn token), so training sees the same tokens generation will produce. Falls back to answer + eos."""
    kw = template_kwargs(processor)
    prompt = processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True, **kw)
    full = processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False, **kw)
    if full.startswith(prompt):
        return full[len(prompt):]
    answer = msgs_full[-1]["content"][0]["text"]
    eos = getattr(processor.tokenizer, "eos_token", "") or ""
    return answer + eos


def train_example(processor, msgs_prompt, msgs_full):
    """Model inputs + labels for one supervised example: the loss covers only the answer tokens."""
    import torch
    inputs = encode(processor, msgs_prompt)
    suffix = answer_suffix(processor, msgs_prompt, msgs_full)
    ans = processor.tokenizer(suffix, add_special_tokens=False, return_tensors="pt")["input_ids"]
    n_prompt = inputs["input_ids"].shape[1]
    out = {}
    for k, v in inputs.items():
        if hasattr(v, "shape") and v.dim() == 2 and v.shape == (1, n_prompt):
            if k == "input_ids":
                out[k] = torch.cat([v, ans], 1)
            elif k == "attention_mask":
                out[k] = torch.cat([v, torch.ones_like(ans)], 1)
            else:  # per-token side channels (token_type_ids, mm_token_type_ids, ...): answer tokens are text = 0
                out[k] = torch.cat([v, torch.zeros_like(ans)], 1)
        else:
            out[k] = v
    labels = out["input_ids"].clone()
    labels[:, :n_prompt] = -100
    out["labels"] = labels
    return out


def lora_targets(model):
    """Full names of the language model's Linear layers (vision tower, projector and lm_head excluded), so LoRA
    works across architectures with different layer names (attention, MLP, linear-attention / DeltaNet blocks)."""
    import torch.nn as nn
    skip = ("visual", "vision", "lm_head", "embed", "multi_modal_projector", "mm_projector", "merger", "audio")
    names = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) or type(mod).__name__ in ("Linear4bit", "Linear8bitLt"):
            if not any(s in name.lower() for s in skip):
                names.append(name)
    if not names:
        raise SystemExit("LoRA 를 붙일 언어 모델 Linear 레이어를 찾지 못했습니다.")
    return names
