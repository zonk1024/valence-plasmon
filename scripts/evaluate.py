#!/usr/bin/env python3
"""Evaluate Plasmon model on holdout test set."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def load_model(model_path, adapter_path=None):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, trust_remote_code=True, device_map="auto"
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, max_new_tokens=512):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, temperature=0.1,
            do_sample=True, top_p=0.9, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def eval_decompose(prediction: str, reference: str) -> dict:
    """Evaluate decompose output — count triple matches."""
    pred_triples = set(line.strip() for line in prediction.split("\n") if line.strip().startswith("("))
    ref_triples = set(line.strip() for line in reference.split("\n") if line.strip().startswith("("))
    
    if not ref_triples:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    
    # Exact match (strict)
    exact_matches = pred_triples & ref_triples
    
    # Fuzzy match — check if subject/predicate/object overlap
    fuzzy_matches = 0
    for pred in pred_triples:
        for ref in ref_triples:
            # Extract just the (s, p, o) part, ignoring metadata
            pred_core = pred.split(")")[0] + ")" if ")" in pred else pred
            ref_core = ref.split(")")[0] + ")" if ")" in ref else ref
            if pred_core.lower() == ref_core.lower():
                fuzzy_matches += 1
                break
    
    precision = fuzzy_matches / len(pred_triples) if pred_triples else 0
    recall = fuzzy_matches / len(ref_triples) if ref_triples else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "exact_matches": len(exact_matches),
        "fuzzy_matches": fuzzy_matches,
        "predicted": len(pred_triples),
        "reference": len(ref_triples),
    }


def eval_query(prediction: str, reference: str) -> dict:
    """Evaluate query output — check if operation plan is valid JSON with correct structure."""
    try:
        pred_plan = json.loads(prediction)
        valid_json = True
    except json.JSONDecodeError:
        return {"valid_json": False, "valid_plan": False, "type_match": False}
    
    try:
        ref_plan = json.loads(reference)
    except json.JSONDecodeError:
        ref_plan = {}
    
    # Check if operations key exists
    valid_plan = "operations" in pred_plan or "fallback" in pred_plan
    
    # Check if operation types match
    pred_types = sorted([op.get("type", "") for op in pred_plan.get("operations", [])])
    ref_types = sorted([op.get("type", "") for op in ref_plan.get("operations", [])])
    type_match = pred_types == ref_types
    
    return {
        "valid_json": valid_json,
        "valid_plan": valid_plan,
        "type_match": type_match,
        "pred_ops": len(pred_plan.get("operations", [])),
        "ref_ops": len(ref_plan.get("operations", [])),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Plasmon model")
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path")
    parser.add_argument("--data", required=True, help="Test data JSONL file or directory")
    parser.add_argument("--limit", type=int, default=None, help="Max examples to evaluate")
    parser.add_argument("--output", default=None, help="Write detailed results to file")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.adapter)

    # Load test data
    data_path = Path(args.data)
    examples = []
    if data_path.is_dir():
        for f in sorted(data_path.rglob("*.jsonl")):
            with open(f) as fh:
                examples.extend(json.loads(line) for line in fh if line.strip())
    else:
        with open(data_path) as f:
            examples = [json.loads(line) for line in f if line.strip()]

    if args.limit:
        examples = examples[:args.limit]

    print(f"Evaluating {len(examples)} examples...")

    results = {"decompose": [], "compose": [], "query": []}
    detailed = []

    for i, ex in enumerate(examples):
        task = "decompose" if "[DECOMPOSE]" in ex["input"] else \
               "compose" if "[COMPOSE]" in ex["input"] else \
               "query" if "[QUERY]" in ex["input"] else "unknown"
        
        prompt = f"{ex['input']}\n---\n"
        prediction = generate(model, tokenizer, prompt)
        reference = ex["output"]

        if task == "decompose":
            metrics = eval_decompose(prediction, reference)
        elif task == "query":
            metrics = eval_query(prediction, reference)
        else:
            metrics = {"generated": True}  # Compose is harder to auto-eval
        
        results[task].append(metrics)
        detailed.append({"task": task, "input": ex["input"][:100], "metrics": metrics})

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(examples)}...")

    # Aggregate
    print("\n=== Results ===")
    
    if results["decompose"]:
        avg_f1 = sum(m["f1"] for m in results["decompose"]) / len(results["decompose"])
        avg_precision = sum(m["precision"] for m in results["decompose"]) / len(results["decompose"])
        avg_recall = sum(m["recall"] for m in results["decompose"]) / len(results["decompose"])
        print(f"\nDECOMPOSE ({len(results['decompose'])} examples):")
        print(f"  F1:        {avg_f1:.3f}")
        print(f"  Precision: {avg_precision:.3f}")
        print(f"  Recall:    {avg_recall:.3f}")

    if results["query"]:
        valid_json = sum(1 for m in results["query"] if m["valid_json"]) / len(results["query"])
        valid_plan = sum(1 for m in results["query"] if m["valid_plan"]) / len(results["query"])
        type_match = sum(1 for m in results["query"] if m["type_match"]) / len(results["query"])
        print(f"\nQUERY ({len(results['query'])} examples):")
        print(f"  Valid JSON: {valid_json:.1%}")
        print(f"  Valid plan: {valid_plan:.1%}")
        print(f"  Type match: {type_match:.1%}")

    if results["compose"]:
        print(f"\nCOMPOSE ({len(results['compose'])} examples): manual review needed")

    if args.output:
        with open(args.output, "w") as f:
            for d in detailed:
                f.write(json.dumps(d) + "\n")
        print(f"\nDetailed results written to {args.output}")


if __name__ == "__main__":
    main()
