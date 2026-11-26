# Low-rank continual learning baselines

This directory provides Seq-LoRA, InfLoRA, SD-LoRA, CL-LoRA, and EWC-LoRA from [low-rank-cl](https://github.com/yaoyz96/low-rank-cl) (upstream commit `d007ef5c13a6d8a7d7db3eedf93f5e796e2ce429`). The upstream MIT license is included. The experiment snapshot also retains the optional long-sequence SD-LoRA checkpointing support and the EWC-LoRA readout evaluation used in our comparisons.

## Setup

From the ECR-LoRA repository root:

```bash
conda env create -f baselines/low-rank-cl/environment.yaml
conda activate low-rank-cl
bash scripts/prepare_data.sh imagenet-a data
# For ImageNet-A/R comparisons using the paper's fixed splits:
python scripts/prepare_rebuttal_data.py --dataset imagenet-a --split paper
cd baselines/low-rank-cl
ln -s ../../data data
```

Use an existing `data` directory or symlink if present. The original Seq-LoRA DomainNet config expects `data/DomainNet`; change its data path to `data/domainnet` if the downloaded directory uses the lowercase name.

## Training

```bash
python main.py --device 0 --config configs/ewclora/imagenet-a.json
python main.py --device 0 --config configs/inflora/imagenet-a.json
python main.py --device 0 --config configs/sdlora/imagenet-a.json
python main.py --device 0 --config configs/cllora/imagenet-a.json
python main.py --device 0 --config configs/baseline/imagenet-a.json
```

The dataset-specific configurations retain the upstream hyperparameters. Use `--save_ckp` to save checkpoints. For additional comparisons, the `*-ecrsplit*.json` and `*-classifier-control-*.json` files preserve the archived experiment settings, with portable data and output paths. Prepare the matching ImageNet-A/R splits from the repository root before running them. Other exact configurations and comparison implementations are documented in [REPRODUCING.md](../../REPRODUCING.md).
