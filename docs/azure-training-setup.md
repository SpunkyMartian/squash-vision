# Azure H100 Training Setup

## Status: GPU Quota Approved

- **40 cores NCadsH100v5** (West US 2) → `Standard_NC40ads_H100_v5` = 1x H100 80GB
- **80 cores NCadsH100v5** (West US 2) → `Standard_NC80adis_H100_v5` = 2x H100 80GB
- **Credits**: $100K Azure (Microsoft Startups)

## Quick Start

### Prerequisites

Install Azure CLI on your Mac:
```bash
brew install azure-cli
az login
```

### One-command setup

```bash
# Creates VM, installs NVIDIA drivers, clones repo, uploads dataset
./training/scripts/azure_setup.sh create

# Start training (runs in tmux, survives SSH disconnect)
./training/scripts/azure_setup.sh train

# Monitor progress
./training/scripts/azure_setup.sh ssh
# then: tmux attach -t training
# or remotely: ssh anvith@<IP> 'tail -20 ~/squash-vision/training_log.txt'

# Download trained weights when done
./training/scripts/azure_setup.sh download

# Stop billing
./training/scripts/azure_setup.sh stop

# Delete everything when fully done
./training/scripts/azure_setup.sh destroy
```

## What the Script Does

1. **Creates** a Spot VM (`Standard_NC40ads_H100_v5`) — ~$2.77/hr on-demand, ~$0.80-1.10/hr Spot
2. **Installs** NVIDIA driver 550, uv, clones the repo, runs `uv sync --extra training`
3. **Uploads** your local `data/dataset/` (19MB) via rsync
4. **Trains** in a tmux session using `training/configs/detector_h100.yaml`
5. **Downloads** weights + metrics to `data/models/detector/squash_player_v2_h100/`

## Training Config (H100)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Model | YOLO11m | Fine-tune from pretrained |
| imgsz | 1280 | Full resolution (the whole point) |
| batch | 16 | H100 80GB handles easily (~40GB VRAM) |
| epochs | 150 | patience=25 will early-stop |
| close_mosaic | 15 | Disables mosaic augmentation for final 15 epochs |

**Expected training time**: ~15-20 minutes for 150 epochs on 458 images.

## Cost Estimate

| Scenario | Price | Training Time | Cost |
|----------|-------|---------------|------|
| H100 Spot | ~$1.00/hr | 20 min | ~$0.35 |
| H100 On-Demand | ~$2.77/hr | 20 min | ~$0.95 |
| VM setup overhead | — | 10 min | included |

Total: **under $1.50** including setup time. Your $100K credits can fund thousands of runs.

## Manual Steps (if you prefer)

### SSH directly
```bash
./training/scripts/azure_setup.sh ssh
```

### Run training manually
```bash
cd ~/squash-vision
PYTHONPATH=src uv run python training/scripts/train_detector.py \
    --config training/configs/detector_h100.yaml
```

### Download weights manually
```bash
# From your Mac
scp anvith@<VM_IP>:~/squash-vision/data/models/detector/squash_player_v2_h100/weights/best.pt \
    data/models/detector/squash_player_v2_h100/weights/best.pt
```

## After Training

Test the new model against the local v1:
```bash
# Process with H100-trained model
make process VIDEO=path/to/video.mp4 \
    ARGS="--model data/models/detector/squash_player_v2_h100/weights/best.pt --calibration data/calibration.json --start-time 600 --duration 300"
```

Expected improvement: 78.8% → 85-90%+ both-player detection (from imgsz 640→1280 scale match).
