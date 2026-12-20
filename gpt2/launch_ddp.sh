
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "Error: CUDA-enabled PyTorch is required for DDP."
    exit 1
fi

GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")

NPROC_PER_NODE="${NPROC_PER_NODE:-$GPU_COUNT}"

if (( NPROC_PER_NODE < 2 )); then
    echo "Error: DDP launcher requires at least 2 GPUs."
    exit 1
fi

if (( NPROC_PER_NODE > GPU_COUNT )); then
    echo "Error: Requested $NPROC_PER_NODE processes, but only $GPU_COUNT GPUs are available."
    exit 1
fi

echo "Launching GPT-2 with $NPROC_PER_NODE GPUs..."

exec torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="$NPROC_PER_NODE" \
    gpt2_train_clean.py "$@"
