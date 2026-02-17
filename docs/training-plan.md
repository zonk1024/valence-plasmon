# Plasmon Training Plan

## Hardware

- **Training**: AMD Gigabyte 9070 OC (16GB VRAM, RDNA 4, ROCm) on Chris's Windows box
- **Inference**: Mac mini M-series (CPU) or any available GPU
- **Framework**: PyTorch + HuggingFace Transformers + PEFT (LoRA/QLoRA)

## Model Ladder

Train the same data on progressively larger models and compare:

| Step | Model | Params | VRAM (QLoRA) | Purpose |
|------|-------|--------|-------------|---------|
| 1 | Qwen2.5 1.5B | 1.5B | ~5-6GB | Prove pipeline, fast iteration |
| 2 | Qwen2.5 3B | 3B | ~8-10GB | Compare quality, find the sweet spot |
| 3 | Qwen3 4B | 4B | ~10-12GB | Stretch — if query planning needs more reasoning |

Start small, ship fast, scale if needed. The 1.5B might be all we need for decompose/compose — query planning is the task most likely to benefit from scale.

## Phase 0: Seed Training Data

We already have the raw materials from Valence v2 seeding:

### Source 1: Seed triple files → NL pairs
- `seed-tier1-thinking-tools.json` (559 triples)
- `seed-tier2-frameworks.json` (504 triples)
- `seed-tier3-human-context.json` (426 triples)
- `seed-tier4-practical.json` (446 triples)
- `seed-tier5-papers.json` (341 triples)
- `seed-predicates.json` (44 triples)
- `seed-self-knowledge.json` (49 triples)

**Process**: Use a large model (Opus/Sonnet) to generate NL descriptions for subgraphs of 5-20 triples each. This gives us compose training data AND decompose training data (reverse the pairs).

### Source 2: Wikipedia articles (already fetched)
The research agents fetched ~27 Wikipedia articles during seeding. The articles themselves are the NL side; the extracted triples are the structured side. Perfect training pairs.

### Source 3: Synthetic query pairs
Generate questions about the seed graph and manually create operation plans. Bootstrap with ~500 hand-crafted query→plan pairs, expand with large model assistance.

### Estimated seed dataset
| Task | Examples |
|------|----------|
| Decompose | ~5,000 |
| Compose | ~5,000 |
| Query | ~2,000 |
| **Total** | **~12,000** |

## Phase 1: LoRA Fine-tuning

### Setup
```bash
# On Windows box with 9070 XT
pip install torch transformers peft datasets accelerate bitsandbytes

# Download base model
huggingface-cli download <model-name> --local-dir ./base-model
```

### Training config
```python
lora_config = LoraConfig(
    r=32,                      # LoRA rank
    lora_alpha=64,             # scaling
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

training_args = TrainingArguments(
    output_dir="./plasmon-lora",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_steps=100,
    logging_steps=10,
    save_steps=500,
    fp16=True,                 # or bf16 if supported
    evaluation_strategy="steps",
    eval_steps=500,
)
```

### Data format
```jsonl
{"text": "[DECOMPOSE] Claude Shannon invented information theory at Bell Labs.\n(Claude Shannon, authored, information theory)\n(Claude Shannon, worked_at, Bell Labs)\n(information theory, is_a, field of study)"}
{"text": "[COMPOSE] (trust, is_a, social construct) | (trust, enables, cooperation) | (trust, related_to, risk of betrayal)\nTrust is a social construct that enables cooperation while involving the risk of betrayal."}
{"text": "[QUERY] How does trust relate to cryptography?\n{\"operations\": [{\"type\": \"combined_query\", \"anchor\": \"trust\", \"target\": \"cryptography\", \"max_hops\": 3}]}"}
```

## Phase 2: Evaluation

### Holdout test set
- 10% of seed data reserved for evaluation
- Additional hand-crafted adversarial examples

### Metrics
- Decompose: triple extraction F1 > 0.8
- Compose: factual accuracy > 0.95, ROUGE-L > 0.5
- Query: plan validity > 0.9, result quality rated by human

### Acceptance criteria
Ship when decompose F1 > 0.75 and query validity > 0.85. Compose is more subjective — human review of 50 samples.

## Phase 3: Nightly Incremental Training

Once Valence v2 is in production:

### Data collection
- Every `POST /triples` with source type "Conversation" = decompose training example
- Every `POST /context` that gets positive inference feedback = compose example
- Agent query patterns logged = query training examples

### Incremental LoRA
- Nightly cron job on Windows box
- Merge new examples into training set
- Short fine-tune (1 epoch on new data, 0.1 epoch on historical)
- Evaluate against holdout
- If metrics improve: deploy new adapter
- If metrics regress: discard, investigate

### Self-reinforcing loop
```
Conversations → Triples (via Plasmon)
                  ↓
              Valence graph enriched
                  ↓
              Better context assembly
                  ↓
              Better feedback signals
                  ↓
              Better training data
                  ↓
              Better Plasmon → Better triples → ...
```

## Phase 4: Quantization & Deployment

### Export
```bash
# Merge LoRA adapter into base model
python merge_lora.py --base ./base-model --adapter ./plasmon-lora --output ./plasmon-merged

# Quantize to GGUF
python convert.py ./plasmon-merged --outtype q5_k_m --outfile plasmon-q5.gguf
```

### Deployment options
1. **llama.cpp server** — HTTP API, lightweight, CPU-friendly
2. **Embedded in valence-engine** — via llama.cpp C bindings in Rust
3. **vLLM** — if GPU inference is available

### Expected performance
- Model size: ~1-2GB (Q5_K_M of 3B model)
- Inference: <100ms per transduction on M-series Mac
- Memory: ~2-3GB RAM
- Throughput: 50+ transductions/second on CPU
