#!/usr/bin/env python3
"""Plasmon training script — fine-tune a base model on NL↔triples tasks."""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)


def load_training_data(data_dir: str) -> list[dict]:
    """Load all JSONL files from data/ subdirectories."""
    examples = []
    data_path = Path(data_dir)
    for jsonl_file in sorted(data_path.rglob("*.jsonl")):
        with open(jsonl_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))
    return examples


def format_example(example: dict) -> str:
    """Format a training example as a single text string.
    
    Input already has [DECOMPOSE]/[COMPOSE]/[QUERY] prefix.
    We format as: <input>\n---\n<output><eos>
    """
    return f"{example['input']}\n---\n{example['output']}"


def tokenize_dataset(examples: list[dict], tokenizer, max_length: int = 2048):
    """Tokenize all examples into a HuggingFace Dataset."""
    texts = [format_example(ex) for ex in examples]
    
    # Tokenize
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
    )
    
    # For causal LM, labels = input_ids (shifted internally by the model)
    encodings["labels"] = encodings["input_ids"].copy()
    
    return Dataset.from_dict(encodings)


def main():
    parser = argparse.ArgumentParser(description="Train Plasmon NL↔triples model")
    parser.add_argument("--model", required=True, help="Path to base model")
    parser.add_argument("--data", default="data/", help="Path to training data directory")
    parser.add_argument("--output", default="checkpoints/plasmon-v1", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha")
    parser.add_argument("--max-length", type=int, default=2048, help="Max sequence length")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--eval-split", type=float, default=0.1, help="Eval split fraction")
    parser.add_argument("--fp16", action="store_true", default=True, help="Use fp16 (default)")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 instead of fp16")
    parser.add_argument("--quantize", action="store_true", help="Use 4-bit QLoRA")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    # Detect device
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"GPU: {device_name} ({vram_gb:.1f}GB)")
    else:
        print("WARNING: No GPU detected, training on CPU (this will be very slow)")

    # Load tokenizer
    print(f"Loading tokenizer from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    print(f"Loading model from {args.model}...")
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if args.quantize:
        try:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            print("Using 4-bit QLoRA")
        except ImportError:
            print("WARNING: bitsandbytes not available, falling back to fp16")
            model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if args.bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    # Apply LoRA
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load and tokenize data
    print(f"Loading training data from {args.data}...")
    raw_examples = load_training_data(args.data)
    print(f"Loaded {len(raw_examples)} examples")

    # Show distribution
    task_counts = {}
    for ex in raw_examples:
        task = ex["input"].split("]")[0] + "]" if "]" in ex["input"] else "unknown"
        task_counts[task] = task_counts.get(task, 0) + 1
    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count}")

    # Split train/eval
    import random
    random.seed(args.seed)
    random.shuffle(raw_examples)
    split_idx = int(len(raw_examples) * (1 - args.eval_split))
    train_examples = raw_examples[:split_idx]
    eval_examples = raw_examples[split_idx:]
    print(f"Train: {len(train_examples)}, Eval: {len(eval_examples)}")

    train_dataset = tokenize_dataset(train_examples, tokenizer, args.max_length)
    eval_dataset = tokenize_dataset(eval_examples, tokenizer, args.max_length)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=250,
        fp16=args.fp16 and not args.bf16,
        bf16=args.bf16,
        seed=args.seed,
        report_to="wandb" if args.wandb else "none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        resume_from_checkpoint=args.resume,
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    print(f"\nStarting training...")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size} x {args.grad_accum} grad accum = {args.batch_size * args.grad_accum} effective")
    print(f"  Learning rate: {args.lr}")
    print(f"  LoRA rank: {args.lora_rank}, alpha: {args.lora_alpha}")
    print(f"  Output: {args.output}")
    print()

    trainer.train(resume_from_checkpoint=args.resume)

    # Save final adapter
    print(f"Saving adapter to {args.output}...")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    # Final eval
    metrics = trainer.evaluate()
    print(f"\nFinal eval loss: {metrics['eval_loss']:.4f}")
    print(f"Perplexity: {torch.exp(torch.tensor(metrics['eval_loss'])):.2f}")
    print("Done!")


if __name__ == "__main__":
    main()
