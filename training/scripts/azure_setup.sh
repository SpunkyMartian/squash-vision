#!/usr/bin/env bash
# Azure H100 VM setup for YOLO11m fine-tuning
# Run from your MacBook. Requires: az cli, ssh keys
#
# Usage:
#   chmod +x training/scripts/azure_setup.sh
#   ./training/scripts/azure_setup.sh          # create VM + setup
#   ./training/scripts/azure_setup.sh train    # SSH in and start training
#   ./training/scripts/azure_setup.sh download # download weights
#   ./training/scripts/azure_setup.sh stop     # deallocate VM (stop billing)
#   ./training/scripts/azure_setup.sh destroy  # delete everything

set -euo pipefail

# ──────────────────────────────────────────────
# Configuration — edit these if needed
# ──────────────────────────────────────────────
RESOURCE_GROUP="squash-training"
VM_NAME="squash-h100"
LOCATION="westus2"
VM_SIZE="Standard_NC40ads_H100_v5"  # 1x H100 80GB, 40 vCPUs, 320GB RAM
ADMIN_USER="anvith"
REPO_URL="https://github.com/SpunkyMartian/squash-vision.git"
LOCAL_DATASET_DIR="data/dataset"
REMOTE_HOME="/home/${ADMIN_USER}"
REMOTE_REPO="${REMOTE_HOME}/squash-vision"

# ──────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────
get_vm_ip() {
    az vm show -g "$RESOURCE_GROUP" -n "$VM_NAME" -d --query publicIps -o tsv 2>/dev/null
}

wait_for_ssh() {
    local ip=$1
    echo "Waiting for SSH to become available..."
    for i in $(seq 1 30); do
        if ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=no "${ADMIN_USER}@${ip}" "echo ok" &>/dev/null; then
            echo "SSH ready."
            return 0
        fi
        sleep 10
    done
    echo "ERROR: SSH not available after 5 minutes"
    exit 1
}

run_remote() {
    local ip=$1
    shift
    ssh -o StrictHostKeyChecking=no "${ADMIN_USER}@${ip}" "$@"
}

# ──────────────────────────────────────────────
# Commands
# ──────────────────────────────────────────────
cmd_create() {
    echo "=== Creating Azure H100 VM ==="

    # Create resource group
    echo "Creating resource group: ${RESOURCE_GROUP} in ${LOCATION}..."
    az group create --name "$RESOURCE_GROUP" --location "$LOCATION" -o none

    # Create VM with spot pricing
    echo "Creating VM: ${VM_NAME} (${VM_SIZE})..."
    echo "  Using Spot pricing (saves ~60-70%)"
    az vm create \
        --resource-group "$RESOURCE_GROUP" \
        --name "$VM_NAME" \
        --image "Canonical:ubuntu-24_04-lts:server:latest" \
        --size "$VM_SIZE" \
        --admin-username "$ADMIN_USER" \
        --generate-ssh-keys \
        --priority Spot \
        --max-price -1 \
        --eviction-policy Deallocate \
        --os-disk-size-gb 128 \
        --output table

    # Open SSH port (usually already open)
    az vm open-port --resource-group "$RESOURCE_GROUP" --name "$VM_NAME" --port 22 -o none 2>/dev/null || true

    local ip
    ip=$(get_vm_ip)
    echo ""
    echo "VM created: ${ip}"
    echo ""

    wait_for_ssh "$ip"
    cmd_setup "$ip"
}

cmd_setup() {
    local ip=${1:-$(get_vm_ip)}
    echo "=== Setting up VM at ${ip} ==="

    # Install NVIDIA drivers + CUDA + Python tooling
    echo "Installing NVIDIA drivers and dependencies..."
    run_remote "$ip" bash -s <<'SETUP_SCRIPT'
set -euo pipefail

# Install NVIDIA drivers
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-driver-550 nvidia-utils-550 2>/dev/null

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

echo "Driver install done. Rebooting to load NVIDIA kernel module..."
SETUP_SCRIPT

    # Reboot to load NVIDIA driver
    echo "Rebooting VM..."
    az vm restart --resource-group "$RESOURCE_GROUP" --name "$VM_NAME" --no-wait -o none
    sleep 30
    wait_for_ssh "$ip"

    # Verify GPU and clone repo
    echo "Verifying GPU and cloning repo..."
    run_remote "$ip" bash -s <<CLONE_SCRIPT
set -euo pipefail
export PATH="\$HOME/.local/bin:\$PATH"

# Verify GPU
echo "=== GPU Status ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Clone repo
if [ ! -d "${REMOTE_REPO}" ]; then
    git clone ${REPO_URL} ${REMOTE_REPO}
fi
cd ${REMOTE_REPO}

# Install dependencies
uv sync --extra training
echo ""
echo "=== Verifying PyTorch CUDA ==="
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
echo ""
echo "Setup complete!"
CLONE_SCRIPT

    # Upload dataset
    echo ""
    echo "=== Uploading dataset (${LOCAL_DATASET_DIR}) ==="
    local script_dir
    script_dir=$(cd "$(dirname "$0")/../.." && pwd)
    rsync -avz --progress \
        "${script_dir}/${LOCAL_DATASET_DIR}/" \
        "${ADMIN_USER}@${ip}:${REMOTE_REPO}/data/dataset/"

    echo ""
    echo "============================================"
    echo "  VM ready! Run training with:"
    echo "    ./training/scripts/azure_setup.sh train"
    echo "============================================"
}

cmd_train() {
    local ip
    ip=$(get_vm_ip)
    echo "=== Starting training on ${ip} ==="

    # Run training in a tmux session so it survives SSH disconnect
    run_remote "$ip" bash -s <<'TRAIN_SCRIPT'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/squash-vision

# Start training in tmux (survives SSH disconnect)
tmux kill-session -t training 2>/dev/null || true
tmux new-session -d -s training "
    cd ~/squash-vision && \
    PYTHONPATH=src uv run python training/scripts/train_detector.py \
        --config training/configs/detector_h100.yaml \
    2>&1 | tee training_log.txt; \
    echo ''; echo 'TRAINING COMPLETE'; echo 'Press enter to close'; read
"
TRAIN_SCRIPT

    echo ""
    echo "Training started in tmux session."
    echo ""
    echo "To monitor:"
    echo "  ssh ${ADMIN_USER}@${ip}"
    echo "  tmux attach -t training"
    echo ""
    echo "To check progress without attaching:"
    echo "  ssh ${ADMIN_USER}@${ip} 'tail -20 ~/squash-vision/training_log.txt'"
    echo ""
    echo "When done, download weights:"
    echo "  ./training/scripts/azure_setup.sh download"
}

cmd_download() {
    local ip
    ip=$(get_vm_ip)
    local script_dir
    script_dir=$(cd "$(dirname "$0")/../.." && pwd)
    local local_dest="${script_dir}/data/models/detector/squash_player_v2_h100"

    echo "=== Downloading trained weights from ${ip} ==="
    mkdir -p "$local_dest"

    # Download the entire training output (weights + metrics + plots)
    rsync -avz --progress \
        "${ADMIN_USER}@${ip}:${REMOTE_REPO}/data/models/detector/squash_player_v2_h100/" \
        "${local_dest}/"

    echo ""
    echo "Weights downloaded to: ${local_dest}"
    if [ -f "${local_dest}/weights/best.pt" ]; then
        echo "Best model: ${local_dest}/weights/best.pt"
        ls -lh "${local_dest}/weights/best.pt"
    fi

    # Also grab the training log
    scp -o StrictHostKeyChecking=no \
        "${ADMIN_USER}@${ip}:${REMOTE_REPO}/training_log.txt" \
        "${local_dest}/training_log.txt" 2>/dev/null || true
}

cmd_ssh() {
    local ip
    ip=$(get_vm_ip)
    echo "Connecting to ${ip}..."
    ssh -o StrictHostKeyChecking=no "${ADMIN_USER}@${ip}"
}

cmd_stop() {
    echo "=== Deallocating VM (stops billing) ==="
    az vm deallocate --resource-group "$RESOURCE_GROUP" --name "$VM_NAME" --no-wait
    echo "VM deallocating. Run './training/scripts/azure_setup.sh start' to resume later."
}

cmd_start() {
    echo "=== Starting VM ==="
    az vm start --resource-group "$RESOURCE_GROUP" --name "$VM_NAME"
    local ip
    ip=$(get_vm_ip)
    echo "VM started: ${ip}"
}

cmd_destroy() {
    echo "=== Deleting resource group ${RESOURCE_GROUP} and all resources ==="
    read -p "Are you sure? (y/N) " confirm
    if [[ "$confirm" =~ ^[Yy]$ ]]; then
        az group delete --name "$RESOURCE_GROUP" --yes --no-wait
        echo "Deletion started (runs in background)."
    else
        echo "Cancelled."
    fi
}

cmd_status() {
    echo "=== VM Status ==="
    az vm show -g "$RESOURCE_GROUP" -n "$VM_NAME" -d \
        --query "{name:name, powerState:powerState, publicIps:publicIps, size:hardwareProfile.vmSize}" \
        -o table 2>/dev/null || echo "VM not found. Run './training/scripts/azure_setup.sh' to create."
}

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
case "${1:-create}" in
    create)   cmd_create ;;
    setup)    cmd_setup ;;
    train)    cmd_train ;;
    download) cmd_download ;;
    ssh)      cmd_ssh ;;
    stop)     cmd_stop ;;
    start)    cmd_start ;;
    destroy)  cmd_destroy ;;
    status)   cmd_status ;;
    *)
        echo "Usage: $0 {create|setup|train|download|ssh|stop|start|destroy|status}"
        echo ""
        echo "  create    Create VM, install deps, upload dataset (first time)"
        echo "  setup     Re-run setup on existing VM"
        echo "  train     Start training in tmux (SSH-safe)"
        echo "  download  Download trained weights to local machine"
        echo "  ssh       SSH into the VM"
        echo "  stop      Deallocate VM (stop billing, keep disk)"
        echo "  start     Start a stopped VM"
        echo "  destroy   Delete everything (VM, disk, resource group)"
        echo "  status    Show VM status"
        exit 1
        ;;
esac
