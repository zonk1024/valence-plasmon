# valence-plasmon

NL↔triples transduction layer for [Valence](https://github.com/zonk1024/valence-v2).

Plasmon is the coupling between natural language and Valence's triple-based knowledge graph. Not a passive translator — every interaction changes the graph's internal state. The interaction is the point.

## What it does

Three transduction modes:

1. **Decompose** — Natural language → triples. Text comes in, structured knowledge comes out.
2. **Compose** — Triples → natural language. Subgraphs rendered as coherent summaries.
3. **Query** — Natural language questions → graph operation plans. Intent becomes traversal.

## Architecture

A small fine-tuned model (1-3B parameters) with task prefixes for all three modes. Trained on:

- **Seed corpus**: Valence's seed triples paired with natural language descriptions
- **Usage feedback**: Nightly incremental training from real conversation→triple pairs
- **Self-reinforcing**: Better transduction → better graph → better training data → better transduction

## Why "Plasmon"?

In physics, a plasmon is a collective excitation at the interface between two media — what happens when a photon hits a surface and transforms into something that propagates through a completely different material. The photon is absorbed, the electron collective is excited, the material's state changes.

Plasmon is the same thing for knowledge: external language stimulus → internal graph state change → altered future behavior. It's a transducer, not a translator.

## Hardware target

- Training: AMD Gigabyte 9070 OC 16GB (QLoRA fine-tuning)
- Inference: CPU or any GPU (1.5-3B model is lightweight)
- Model ladder: Qwen2.5 1.5B → 3B → Qwen3 4B (same data, compare quality)

## Status

Design phase. Part of the Valence ecosystem.

## Related

- [valence-v2](https://github.com/zonk1024/valence-v2) — The knowledge substrate
- [Valence engine design docs](https://github.com/zonk1024/valence-v2/tree/master/docs)

## License

MIT
