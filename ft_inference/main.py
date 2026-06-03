import gc
import os
import threading
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ADAPTERS_ROOT = Path(os.getenv("ADAPTERS_PATH", "/adapters"))
HF_TOKEN = os.getenv("HF_TOKEN")

MODEL_MAP = {
    "phi3":   "microsoft/Phi-3-mini-4k-instruct",
    "llama3": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma2": "google/gemma-2-2b-it",
}

SYSTEM_PROMPT = (
    "You are an expert on EU VAT regulations, specifically the ViDA "
    "(VAT in the Digital Age) package. Answer questions concisely and factually."
)

app = FastAPI(title="Fine-tuned inference service")

_lock = threading.Lock()
_current_model_key: Optional[str] = None
_model = None
_tokenizer = None


def _unload():
    global _model, _tokenizer, _current_model_key
    if _model is not None:
        del _model
        del _tokenizer
        _model = None
        _tokenizer = None
        _current_model_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load(model_key: str):
    global _model, _tokenizer, _current_model_key

    adapter_path = ADAPTERS_ROOT / model_key / "adapter"
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"No adapter found at {adapter_path}. Run training first."
        )

    if _current_model_key == model_key:
        return 

    _unload()

    hf_model = MODEL_MAP[model_key]
    print(f"Loading {model_key} ({hf_model}) + adapter…")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_path), token=HF_TOKEN
    )
    tokenizer.pad_token = tokenizer.eos_token

    kwargs = {
        "quantization_config": bnb_cfg,
        "device_map": "auto",
        "token": HF_TOKEN,
    }
    if model_key == "phi3":
        kwargs["attn_implementation"] = "eager"

    base = AutoModelForCausalLM.from_pretrained(hf_model, **kwargs)
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()

    _tokenizer = tokenizer
    _model = model
    _current_model_key = model_key
    print(f"{model_key} loaded.")


def _generate(question: str, context: str, model_key: str) -> str:
    if context:
        user_content = (
            f"Use the following context to answer the question.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )
    else:
        user_content = question

    if model_key == "gemma2":
        messages = [
            {"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user_content}"},
        ]
    else:
        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
        ]
    prompt = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.1,
            pad_token_id=_tokenizer.eos_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(generated, skip_special_tokens=True).strip()


class GenerateRequest(BaseModel):
    question: str
    model: str = "phi3"
    context: str = ""


class GenerateResponse(BaseModel):
    answer: str
    model: str


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if req.model not in MODEL_MAP:
        raise HTTPException(400, f"model must be one of {list(MODEL_MAP)}")

    adapter_path = ADAPTERS_ROOT / req.model / "adapter"
    if not adapter_path.exists():
        raise HTTPException(
            503,
            f"Adapter for {req.model} not found at {adapter_path}. Run training first.",
        )

    with _lock:
        _load(req.model)
        answer = _generate(req.question, req.context, req.model)

    return GenerateResponse(answer=answer, model=req.model)


@app.get("/health")
def health():
    available = [
        k for k in MODEL_MAP
        if (ADAPTERS_ROOT / k / "adapter").exists()
    ]
    return {"status": "ok", "adapters_available": available, "loaded": _current_model_key}
