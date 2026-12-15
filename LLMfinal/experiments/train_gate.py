"""QLoRA SFT for answerability and evidence selection; never trains on test rows."""
import argparse
import hashlib
import json
from pathlib import Path
from gate_data import read_examples, messages_for
from gate_model import prompt_messages

CHECKPOINTING_KWARGS = {"use_reentrant": False}


def encode_example(row, tokenizer, max_length):
    prompt = tokenizer.apply_chat_template(prompt_messages(row["sources"], messages_for(row)),
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(json.dumps(row["target"], ensure_ascii=False), add_special_tokens=False)
    target += [tokenizer.eos_token_id]
    if len(prefix) + len(target) > max_length:
        raise ValueError("입력 길이 초과 (자동 잘림 금지): " + row["id"])
    return {"input_ids": prefix + target, "attention_mask": [1] * (len(prefix) + len(target)),
            "labels": [-100] * len(prefix) + target}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()
    rows = read_examples(args.dataset)
    splits = {split: [r for r in rows if r["split"] == split] for split in ("train", "validation")}
    for split, examples in splits.items():
        if {r["target"]["answerable"] for r in examples} != {True, False}:
            raise ValueError(split + "에는 검증된 답변 가능/불가능 사례가 모두 필요합니다.")
    if args.output.exists():
        raise ValueError("새 출력 경로를 지정하세요. 기존 학습 결과를 덮어쓰지 않습니다.")
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA 학습에는 CUDA GPU가 필요합니다.")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    tokenizer.pad_token = tokenizer.eos_token
    datasets = {split: Dataset.from_list([encode_example(row, tokenizer, args.max_length) for row in examples])
                for split, examples in splits.items()}
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.base, revision=args.revision, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    resolved_revision = getattr(model.config, "_commit_hash", None)
    model.config.use_cache = False
    # Trainer owns checkpointing configuration. Frozen embeddings do not supply
    # grad-requiring inputs, so use the non-reentrant implementation explicitly.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                           target_modules="all-linear", task_type="CAUSAL_LM"))
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("학습 가능한 LoRA 파라미터가 없습니다.")
    model.print_trainable_parameters()

    def collate(features):
        width = max(len(f["input_ids"]) for f in features)
        return {key: torch.tensor([f[key] + [pad] * (width - len(f[key])) for f in features])
                for key, pad in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100))}

    settings = TrainingArguments(output_dir=str(args.output), num_train_epochs=args.epochs,
        max_steps=args.max_steps, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=2e-4, warmup_ratio=0.1,
        gradient_checkpointing=True, bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing_kwargs=CHECKPOINTING_KWARGS.copy(),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, logging_steps=1,
        report_to="none", seed=42, data_seed=42)
    trainer = Trainer(model=model, args=settings, train_dataset=datasets["train"],
                      eval_dataset=datasets["validation"], data_collator=collate)
    trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(args.output / "adapter")
    metadata = {"base": args.base, "revision": args.revision, "resolved_revision": resolved_revision,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "counts": {s: len(v) for s, v in splits.items()}, "settings": settings.to_dict(),
        "test_used_for_training": False,
        "data_validation_counts": {s: {"human_reviewed": sum(r.get("reviewed") is True for r in v),
            "public_label_automatic": sum(r.get("reviewed") is False for r in v)} for s, v in splits.items()}}
    (args.output / "training_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
