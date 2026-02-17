# Plasmon Training Setup — Windows + AMD 9070

## Hardware
- AMD Gigabyte 9070 OC (16GB VRAM, RDNA 4, gfx1201)
- ROCm 7.2 via WSL2 (officially supported)
- PyTorch 2.9.1 + ROCm 7.2

## Prerequisites (Windows side)

1. **AMD Adrenalin drivers**: Install "AMD Software: Adrenalin Edition 26.1.1 for WSL2" (or newer)
   - Download from AMD.com → Drivers → RX 9070
   - Must be the WSL2-compatible version

2. **WSL2 with Ubuntu 24.04**:
   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --set-default Ubuntu-24.04
   ```

## Setup (WSL2 side)

### 1. Install ROCm 7.2

Follow AMD's official guide, but the essentials:

```bash
# Add AMD's package repo
sudo apt update && sudo apt install -y wget gnupg2
wget https://repo.radeon.com/rocm/rocm.gpg.key -O - | sudo gpg --dearmor -o /etc/apt/keyrings/rocm.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2 noble main" | sudo tee /etc/apt/sources.list.d/rocm.list

sudo apt update
sudo apt install -y rocm-hip-runtime rocm-dev

# Verify
rocminfo | grep "gfx"
# Should show gfx1201 (RDNA 4)
```

### 2. Install PyTorch with ROCm

```bash
# Create a venv
sudo apt install -y python3-venv python3-pip
python3 -m venv ~/plasmon-env
source ~/plasmon-env/bin/activate

# Install PyTorch 2.9.1 with ROCm 7.2
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2

# Verify GPU is visible
python3 -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# Should print: True / AMD Radeon RX 9070
```

### 3. Install training dependencies

```bash
pip install transformers datasets peft accelerate bitsandbytes-rocm
pip install wandb  # optional, for tracking runs

# Clone the repo
git clone https://github.com/zonk1024/valence-plasmon.git ~/plasmon
cd ~/plasmon
```

### 4. Download base model

```bash
# Start with Qwen2.5 1.5B (step 1 of model ladder)
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/qwen2.5-1.5b

# Later: Qwen2.5 3B (step 2)
# huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir ~/models/qwen2.5-3b
```

### 5. Verify training works

```bash
python3 -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

model_path = '$HOME/models/qwen2.5-1.5b'
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map='auto'
)

lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    lora_dropout=0.05,
    task_type='CAUSAL_LM',
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Should show ~1-2% trainable params

print(f'GPU memory: {torch.cuda.memory_allocated()/1e9:.1f}GB / {torch.cuda.get_device_properties(0).total_mem/1e9:.1f}GB')
print('Ready to train!')
"
```

## ROCm Troubleshooting

### GPU not detected
```bash
# Check if HSA agent is visible
rocminfo | grep -A5 "Agent"

# If not, ensure Adrenalin WSL2 driver is installed on Windows side
# and WSL kernel is 5.15+
uname -r
```

### Performance issues
```bash
# Disable SDMA (known WSL2 fix)
export HSA_ENABLE_SDMA=0

# Force system HIP libraries (prevents PyTorch using bundled incompatible ones)
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH

# For MIOpen cache (speeds up repeated runs)
export MIOPEN_USER_DB_PATH=$HOME/.miopen
mkdir -p $MIOPEN_USER_DB_PATH
```

### bitsandbytes for QLoRA
```bash
# Standard bitsandbytes doesn't support ROCm
# Use the ROCm fork:
pip install bitsandbytes-rocm

# If that fails, try without quantization (full fp16 LoRA)
# 1.5B model fits in fp16 on 16GB easily (~3GB)
```

## Running Training

Once setup is verified:

```bash
cd ~/plasmon
source ~/plasmon-env/bin/activate
export HSA_ENABLE_SDMA=0

python3 scripts/train.py \
  --model ~/models/qwen2.5-1.5b \
  --data data/ \
  --output checkpoints/qwen2.5-1.5b-plasmon-v1 \
  --epochs 3 \
  --batch-size 4 \
  --lora-rank 32 \
  --lr 2e-4
```

(Training script to be written — this is the target interface.)

## Export for Mac mini inference

After training:

```bash
# Merge LoRA into base model
python3 scripts/merge_lora.py \
  --base ~/models/qwen2.5-1.5b \
  --adapter checkpoints/qwen2.5-1.5b-plasmon-v1 \
  --output merged/qwen2.5-1.5b-plasmon

# Convert to GGUF (needs llama.cpp)
git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp
cd ~/llama.cpp && make

python3 convert_hf_to_gguf.py ~/plasmon/merged/qwen2.5-1.5b-plasmon \
  --outtype q5_k_m \
  --outfile ~/plasmon/models/plasmon-1.5b-q5.gguf

# Copy to Mac mini
scp ~/plasmon/models/plasmon-1.5b-q5.gguf macmini:~/models/
```
