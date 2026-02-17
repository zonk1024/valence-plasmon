#!/usr/bin/env bash
# Export a trained Plasmon model to GGUF for CPU inference
# Usage: export_gguf.sh <base_model> <adapter> <output_name> [quant_type]
set -euo pipefail

BASE="${1:?Usage: export_gguf.sh <base_model> <adapter> <output_name> [quant_type]}"
ADAPTER="${2:?}"
NAME="${3:?}"
QUANT="${4:-q5_k_m}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
MERGED_DIR="$PROJECT_DIR/models/merged/$NAME"
OUTPUT="$PROJECT_DIR/models/$NAME-$QUANT.gguf"

echo "=== Step 1: Merge LoRA adapter ==="
python3 "$SCRIPT_DIR/merge_lora.py" \
    --base "$BASE" \
    --adapter "$ADAPTER" \
    --output "$MERGED_DIR"

echo ""
echo "=== Step 2: Convert to GGUF ==="

# Find llama.cpp
LLAMA_CPP="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
if [ ! -d "$LLAMA_CPP" ]; then
    echo "llama.cpp not found at $LLAMA_CPP"
    echo "Clone it: git clone https://github.com/ggerganov/llama.cpp $LLAMA_CPP"
    echo "Then: cd $LLAMA_CPP && make"
    exit 1
fi

python3 "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED_DIR" \
    --outtype "$QUANT" \
    --outfile "$OUTPUT"

echo ""
echo "=== Done ==="
echo "GGUF model: $OUTPUT"
echo "Size: $(du -h "$OUTPUT" | cut -f1)"
echo ""
echo "Test with: $LLAMA_CPP/llama-cli -m $OUTPUT -p '[DECOMPOSE] Claude Shannon invented information theory.\n---\n'"
