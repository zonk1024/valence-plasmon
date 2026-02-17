#!/usr/bin/env python3
"""Merge a LoRA adapter back into the base model."""

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--base", required=True, help="Path to base model")
    parser.add_argument("--adapter", required=True, help="Path to LoRA adapter")
    parser.add_argument("--output", required=True, help="Output path for merged model")
    parser.add_argument("--bf16", action="store_true", help="Save in bf16 (default: fp16)")
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.bf16 else torch.float16

    print(f"Loading base model from {args.base}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="cpu",  # merge on CPU to avoid GPU memory issues
    )

    print(f"Loading adapter from {args.adapter}...")
    model = PeftModel.from_pretrained(model, args.adapter)

    print("Merging adapter into base model...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {args.output}...")
    model.save_pretrained(args.output, safe_serialization=True)

    # Also save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    tokenizer.save_pretrained(args.output)

    print("Done! Merged model ready for quantization.")


if __name__ == "__main__":
    main()
