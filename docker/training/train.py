import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# ── model registry ────────────────────────────────────────────────────────────
MODEL_MAP = {
    "phi3":   "microsoft/Phi-3-mini-4k-instruct",
    "llama3": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma2": "google/gemma-2-2b-it",
}

DATA_FILE   = Path("/workspace/data/general_questions.json")
OUTPUT_ROOT = Path("/workspace/adapters")

SYSTEM_PROMPT = (
    "You are an expert on EU VAT regulations, specifically the ViDA "
    "(VAT in the Digital Age) package. Answer questions concisely and factually."
)


# ── dataset helpers ───────────────────────────────────────────────────────────
def load_dataset(data_file: Path) -> Dataset:
    with open(data_file, encoding="utf-8") as f:
        items = json.load(f)

    # Keep only items that have an answer
    items = [i for i in items if i.get("answer", "").strip()]
    if not items:
        raise ValueError(f"No answered questions found in {data_file}")

    print(f"Loaded {len(items)} answered Q&A pairs for training")
    return Dataset.from_list(items)


def format_sample(example: dict, tokenizer, no_system: bool = False) -> dict:
    if no_system:
        messages = [
            {"role": "user",      "content": f"{SYSTEM_PROMPT}\n\n{example['question']}"},
            {"role": "assistant", "content": example["answer"]},
        ]
    else:
        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": example["question"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


def train(model_key: str) -> None:
    hf_model = MODEL_MAP[model_key]
    out_dir   = OUTPUT_ROOT / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.getenv("HF_TOKEN")
    if model_key in ("llama3", "gemma2") and not hf_token:
        raise EnvironmentError(
            f"{hf_model} is a gated model — set HF_TOKEN env var first."
        )

    print(f"Loading tokenizer: {hf_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        hf_model,
        token=hf_token,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading model in 4-bit: {hf_model}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        hf_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        token=hf_token,
        attn_implementation="eager",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    no_system = model_key == "gemma2"
    raw_dataset = load_dataset(DATA_FILE)
    dataset = raw_dataset.map(
        lambda ex: format_sample(ex, tokenizer, no_system=no_system),
        remove_columns=raw_dataset.column_names,
    )

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=5,
        save_strategy="epoch",
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        tokenizer=tokenizer,
    )

    print(f"Starting training — {len(dataset)} samples, {training_args.num_train_epochs} epochs")
    trainer.train()

    adapter_path = out_dir / "adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"Adapter saved to {adapter_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_MAP.keys()), required=True)
    args = parser.parse_args()
    train(args.model)
