#!/usr/bin/env python3
"""Lightweight HTTP server for Plasmon inference.

Runs alongside Valence engine. Exposes /decompose, /compose, /query endpoints.
For production, use llama.cpp server with the GGUF model instead.
"""

import argparse
import json
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Global model reference
MODEL = None
TOKENIZER = None


def generate(prompt: str, max_new_tokens: int = 512, temperature: float = 0.1) -> str:
    inputs = TOKENIZER(prompt, return_tensors="pt").to(MODEL.device)
    with torch.no_grad():
        outputs = MODEL.generate(
            **inputs, max_new_tokens=max_new_tokens, temperature=temperature,
            do_sample=temperature > 0, top_p=0.9, repetition_penalty=1.1,
            eos_token_id=TOKENIZER.eos_token_id, pad_token_id=TOKENIZER.pad_token_id,
        )
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return TOKENIZER.decode(generated, skip_special_tokens=True).strip()


class PlasmonHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(content_length)) if content_length else {}
        
        text = body.get("text", body.get("input", ""))
        max_tokens = body.get("max_tokens", 512)
        temperature = body.get("temperature", 0.1)

        if self.path == "/decompose":
            prompt = f"[DECOMPOSE] {text}\n---\n"
        elif self.path == "/compose":
            prompt = f"[COMPOSE] {text}\n---\n"
        elif self.path == "/query":
            prompt = f"[QUERY] {text}\n---\n"
        elif self.path == "/raw":
            prompt = text  # Direct prompt, no prefix
        elif self.path == "/health":
            self._respond(200, {"status": "ok", "model": "plasmon"})
            return
        else:
            self._respond(404, {"error": f"Unknown endpoint: {self.path}"})
            return

        result = generate(prompt, max_tokens, temperature)
        self._respond(200, {"result": result, "mode": self.path.lstrip("/")})

    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {"status": "ok", "model": "plasmon"})
        else:
            self._respond(404, {"error": "Use POST for inference"})

    def _respond(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        pass  # Quiet logging


def main():
    global MODEL, TOKENIZER

    parser = argparse.ArgumentParser(description="Plasmon HTTP inference server")
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path")
    parser.add_argument("--port", type=int, default=8422, help="Port (default: 8422)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda)")
    args = parser.parse_args()

    print(f"Loading model...")
    TOKENIZER = AutoTokenizer.from_pretrained(args.adapter or args.model, trust_remote_code=True)
    if TOKENIZER.pad_token is None:
        TOKENIZER.pad_token = TOKENIZER.eos_token
    
    MODEL = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True, device_map=args.device,
    )
    if args.adapter:
        MODEL = PeftModel.from_pretrained(MODEL, args.adapter)
    MODEL.eval()

    server = HTTPServer((args.host, args.port), PlasmonHandler)
    print(f"Plasmon serving on http://{args.host}:{args.port}")
    print(f"Endpoints: POST /decompose, /compose, /query, /health")
    server.serve_forever()


if __name__ == "__main__":
    main()
