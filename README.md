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

## Datasets

- **CIFAR-100:** downloaded automatically by torchvision.
- **ImageNet-A:** [download](https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar).
- **ImageNet-R:** [download](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar).
- **DomainNet:** [download](https://ai.bu.edu/M3SDA/).

Place the datasets under `data/`, or use the provided preparation script:

```bash
bash scripts/prepare_data.sh all data
```

ImageNet-A and ImageNet-R use the fixed train/test split manifests included in the repository.

## Training

The configurations for ECR-LoRA are provided in `configs/`. Run a benchmark with:

```bash
python main.py --device 0 --config configs/cifar100.json
python main.py --device 0 --config configs/imagenet-a.json
python main.py --device 0 --config configs/imagenet-r.json
python main.py --device 0 --config configs/domainnet.json
```

Each configuration includes the experiment seeds. To run an individual seed, append `--seed 0`. Model checkpoints are not saved by default; use `--save_ckp` to enable saving.

### Baselines

The baseline implementations and configurations are available in [`baselines/low-rank-cl`](baselines/low-rank-cl). For example, after following the [baseline setup instructions](baselines/low-rank-cl/README.md), run EWC-LoRA with:

```bash
cd baselines/low-rank-cl
python main.py --device 0 --config configs/ewclora/imagenet-a.json
```

See [reproduction instructions](REPRODUCING.md) for the complete experimental setup and configurations.

## Acknowledgments

Our implementation builds on [EWC-LoRA (low-rank-cl)](https://github.com/yaoyz96/low-rank-cl), released with [Revisiting Weight Regularization for Low-Rank Continual Learning](https://arxiv.org/abs/2602.17559). We thank the authors for releasing their code and the implementations of earlier low-rank continual learning methods.
