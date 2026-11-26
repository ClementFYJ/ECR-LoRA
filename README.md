# ECR-LoRA: Evolving Core LoRA and Complementary Residual LoRAs for Class-Incremental Learning

[![PyTorch](https://img.shields.io/badge/PyTorch-Implementation-blue.svg)](https://pytorch.org/)

ECR-LoRA addresses the trade-off between knowledge sharing and task specialization in rehearsal-free class-incremental learning. It divides a frozen Vision Transformer into an evolving, fixed-rank Core LoRA in the early blocks and complementary task-specific Residual LoRAs in the later blocks. Subspace-compatible learning and Fisher-guided consolidation progressively accumulate transferable knowledge, while core-error reweighting and residual-mix consistency promote complementary specialization. An entropy-guided Core prior calibrates residual predictions without task identities or exemplar replay. Experiments on four class-incremental learning benchmarks demonstrate a favorable stability–plasticity trade-off.

![Overview of ECR-LoRA](assets/ecr_lora_overview.png)

## Overview

This repository provides PyTorch implementations and experiment configurations for:

- **ECR-LoRA** (ours)
- Seq-LoRA
- InfLoRA
- SD-LoRA
- CL-LoRA
- EWC-LoRA

## Requirements

ECR-LoRA is tested with:

- Python 3.8.20
- PyTorch 1.11.0
- torchvision 0.12.0
- timm 0.6.7
- CUDA 11.3

## Installation

```bash
git clone https://github.com/ClementFYJ/ECR-LoRA.git
cd ECR-LoRA
conda env create -f environment.yaml
conda activate ecrlora
```

The pretrained ImageNet-21K ViT-B/16 weights are downloaded automatically on the first run.

## Datasets

- **CIFAR-100:** downloaded automatically by torchvision.
- **ImageNet-A:** [download](https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar).
- **ImageNet-R:** [download](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar).
- **DomainNet:** [download](https://ai.bu.edu/M3SDA/).

Place the datasets under `data/`, or use the provided preparation script:

```bash
bash scripts/prepare_data.sh imagenet-a data
```

Replace `imagenet-a` with `imagenet-r`, `domainnet`, or `cifar100` as needed. ImageNet-A and ImageNet-R use the included fixed train/test splits.

## Training

The configurations for ECR-LoRA are provided in `configs/`. Run a benchmark with:

```bash
python main.py --device 0 --config configs/cifar100.json
python main.py --device 0 --config configs/imagenet-a.json
python main.py --device 0 --config configs/imagenet-r.json
python main.py --device 0 --config configs/domainnet.json
```

Each configuration includes the experiment seeds. To run an individual seed, append `--seed 0`. All-scan and Core-prior accuracy are reported during training. Model checkpoints are not saved by default; use `--save_ckp` to enable saving.

### Baselines

The other methods and their configurations are available in [`baselines/low-rank-cl`](baselines/low-rank-cl). They can be run in the same environment:

```bash
conda activate ecrlora
python scripts/prepare_imagenet_splits.py --dataset imagenet-a
cd baselines/low-rank-cl
ln -s ../../data data
```

For ImageNet-R, prepare its split in the same way. The split preparation is not needed for CIFAR-100 or DomainNet. If `data` already points to the dataset directory, skip the symlink command.

Run any of the baseline methods with, for example:

```bash
python main.py --device 0 --config configs/ewclora/imagenet-a.json
python main.py --device 0 --config configs/inflora/imagenet-a.json
python main.py --device 0 --config configs/sdlora/imagenet-a.json
python main.py --device 0 --config configs/cllora/imagenet-a.json
python main.py --device 0 --config configs/baseline/imagenet-a.json
```

## Acknowledgments

Our implementation builds on [EWC-LoRA (low-rank-cl)](https://github.com/yaoyz96/low-rank-cl), released with [Revisiting Weight Regularization for Low-Rank Continual Learning](https://arxiv.org/abs/2602.17559). We thank the authors for releasing their code and the implementations of earlier low-rank continual learning methods.
