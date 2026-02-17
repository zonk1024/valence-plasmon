# Plasmon Design

## The Problem

Valence v2 thinks in triples. The world thinks in language. Every agent, every user, every model that wants to use Valence needs to bridge that gap. Today that bridge is manual — you have to know node names, predicates, query patterns. Plasmon makes it automatic.

## Three Modes

### Decompose (NL → Triples)

Input: "Claude Shannon invented information theory at Bell Labs in 1948"

Output:
```
(Claude Shannon, authored, information theory)
(Claude Shannon, worked_at, Bell Labs)
(information theory, sourced_from, A Mathematical Theory of Communication)
(A Mathematical Theory of Communication, valid_during, 1948)
```

Challenges:
- Ambiguity: "bank" → financial institution or river bank?
- Granularity: one sentence might yield 1-10 triples
- Predicate selection: choosing from the predicate vocabulary
- Coreference: "he" → Claude Shannon
- Implicit knowledge: "invented" implies authored, is_a creator, etc.

### Compose (Triples → NL)

Input: subgraph around "trust" (10-50 triples)

Output: "Trust is a social construct that enables cooperation and economic growth. It involves risk of betrayal and serves as a form of social capital. In Valence, trust is earned through utility and measured via PageRank of DID nodes."

Challenges:
- Coherent narrative from disconnected triples
- Prioritization: which triples matter most for this context?
- Not just listing facts — synthesis
- Respecting confidence scores (don't state uncertain things as fact)

### Query (NL → Graph Operations)

Input: "How does trust relate to cryptography?"

Output (operation plan):
```json
{
  "operations": [
    {"type": "find_node", "query": "trust"},
    {"type": "find_node", "query": "cryptography"},
    {"type": "combined_query", "anchor": "trust", "target": "cryptography", "max_hops": 3},
    {"type": "context_assembly", "nodes": ["trust", "cryptography"], "max_triples": 30}
  ]
}
```

Challenges:
- Intent classification: is this a search, a traversal, a comparison?
- Fuzzy node matching: "Shannon" → "Claude Shannon"
- Multi-step plans for complex questions
- Knowing when to give up (no path exists)

## Model Architecture

### Base Model Selection

Target: 1-3B parameter model. Candidates:
- Phi-3 Mini (3.8B) — strong reasoning for size
- Qwen2.5 (1.5B/3B) — good multilingual, efficient
- SmolLM2 (1.7B) — designed for edge deployment
- Gemma 2 (2B) — Google's efficient small model

### Fine-tuning Approach

**LoRA** (Low-Rank Adaptation):
- Rank 16-64, targeting attention layers
- Train on AMD 9070 XT (16GB VRAM)
- Estimated training time: hours, not days

**Task prefixes**:
```
[DECOMPOSE] Claude Shannon invented information theory at Bell Labs in 1948
[COMPOSE] (Claude Shannon, authored, information theory) | (Claude Shannon, worked_at, Bell Labs) | ...
[QUERY] How does trust relate to cryptography?
```

### Training Data

**Phase 0 — Seed (before any usage)**:
- Valence seed triples → generate NL descriptions with a large model
- Wikipedia articles → extract triples (we already have this from seeding!)
- Synthetic Q&A pairs over the seed graph
- ~10K-50K examples

**Phase 1 — Usage feedback (after v2 goes live)**:
- Every conversation that deposits triples = training pair
- Every context assembly that gets positive feedback = query training pair
- Inference feedback signals (cited/relevant/ignored) weight training examples
- Nightly incremental LoRA updates

**Phase 2 — Self-reinforcing**:
- Better transduction → richer graph → more training data → better transduction
- The model improves the graph that improves the model
- Convergence monitored by transduction quality metrics

## Evaluation

### Decompose metrics
- Triple extraction F1 (precision/recall against gold triples)
- Predicate accuracy (did it pick the right predicate?)
- Entity normalization (did "Shannon" resolve to "Claude Shannon"?)

### Compose metrics
- Factual accuracy (no hallucinated facts beyond the input triples)
- Coherence (reads like natural text, not a list)
- Coverage (what fraction of input triples are represented?)

### Query metrics
- Operation plan validity (does it compile against the API?)
- Result quality (does executing the plan answer the question?)
- Efficiency (minimal operations for the answer)

## Deployment

### Inference
- GGUF quantized (Q4_K_M or Q5_K_M) for CPU inference
- ~1-2GB model file
- <100ms per transduction on modern hardware
- Can run on the same machine as Valence engine

### Integration
- HTTP API alongside or embedded in Valence engine
- Or standalone microservice
- Valence engine calls Plasmon for NL endpoints
- Plasmon calls Valence for graph operations during query planning

### Topology
```
User/Agent → Plasmon → Valence Engine
                ↑            |
                └────────────┘
              (graph ops for query planning)
```

## Open Questions

1. **Embedded vs. standalone?** Plasmon as a library linked into valence-engine vs. separate service. Embedded is simpler, standalone is more flexible.

2. **Base model choice** needs benchmarking. The 1.5B-3B range is the sweet spot but specific model matters.

3. **Predicate vocabulary**: fixed set from seed, or open-ended? Open-ended is more flexible but harder to train. Fixed set with `related_to` escape hatch matches Valence's philosophy.

4. **Multi-turn decomposition**: should Plasmon handle full conversations or just single utterances? Conversations need coreference resolution across turns.

5. **Confidence estimation**: can Plasmon estimate its own confidence in a transduction? Low confidence → fall back to `related_to` predicate or ask for clarification.

6. **Language support**: English first, but the architecture should support multilingual. The graph is language-agnostic (triples don't have a language), so only Plasmon needs multilingual capability.
