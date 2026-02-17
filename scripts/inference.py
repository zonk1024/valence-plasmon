#!/usr/bin/env python3
"""Run Plasmon inference — decompose, compose, or query."""

import argparse
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def load_model(model_path: str, adapter_path: str = None, device: str = "auto"):
    """Load base model with optional LoRA adapter."""
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path or model_path, trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map=device,
    )
    
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 512, temperature: float = 0.1):
    """Generate a response from the model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    # Decode only the generated part
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def decompose(model, tokenizer, text: str) -> str:
    """NL → triples."""
    prompt = f"[DECOMPOSE] {text}\n---\n"
    return generate(model, tokenizer, prompt)


def compose(model, tokenizer, triples: str) -> str:
    """Triples → NL."""
    prompt = f"[COMPOSE] {triples}\n---\n"
    return generate(model, tokenizer, prompt)


def query(model, tokenizer, question: str) -> str:
    """NL question → graph operation plan."""
    prompt = f"[QUERY] {question}\n---\n"
    return generate(model, tokenizer, prompt)


def main():
    parser = argparse.ArgumentParser(description="Plasmon inference")
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path")
    parser.add_argument("--mode", choices=["decompose", "compose", "query"], required=True)
    parser.add_argument("--input", type=str, default=None, help="Input text (or read from stdin)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--interactive", action="store_true", help="Interactive REPL mode")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda)")
    args = parser.parse_args()

    print(f"Loading model...", file=sys.stderr)
    model, tokenizer = load_model(args.model, args.adapter, args.device)
    print(f"Ready.", file=sys.stderr)

    dispatch = {"decompose": decompose, "compose": compose, "query": query}
    fn = dispatch[args.mode]

    if args.interactive:
        print(f"Plasmon [{args.mode}] — type input, Ctrl+D to exit", file=sys.stderr)
        while True:
            try:
                text = input(f"[{args.mode}]> ")
                if not text.strip():
                    continue
                result = fn(model, tokenizer, text)
                print(result)
                print()
            except EOFError:
                break
    elif args.input:
        result = fn(model, tokenizer, args.input)
        print(result)
    else:
        text = sys.stdin.read().strip()
        if text:
            result = fn(model, tokenizer, text)
            print(result)


if __name__ == "__main__":
    main()
