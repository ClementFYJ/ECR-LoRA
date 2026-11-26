# Reproducibility guide

This document records the complete protocol needed to reproduce the main
experiments. All paths in the released configs are relative to the package
root, and all reported results use seeds 0, 1, and 2.

## 1. Create and verify the environment

```bash
conda env create -f environment.yaml
conda activate ecrlora
python scripts/check_environment.py
```

The reference software stack is Python 3.8.20, PyTorch 1.11.0,
torchvision 0.12.0, CUDA 11.3, and timm 0.6.7. The full dependency versions
are pinned in `environment.yaml` and `requirements.txt`.

## 2. Run the synthetic test

```bash
bash scripts/run_smoke.sh -1
```

This test uses generated images, does not download data or pretrained weights,
and exercises model construction, optimization, Fisher estimation, task-end
consolidation, and evaluation.

## 3. Prepare a benchmark

For example:

```bash
bash scripts/prepare_data.sh imagenet-a data
python scripts/check_data.py --root data --dataset imagenet-a
```

The ImageNet-A and ImageNet-R train/test manifests are included under
`dataloaders/splits/`; their split seed is fixed at 42 and is independent of
the training seed. DomainNet uses the included five-domain split files.

## 4. Reproduce the three-seed runs

```bash
bash scripts/run_main.sh cifar100 0 "0 1 2"
bash scripts/run_main.sh imagenet-a 0 "0 1 2"
bash scripts/run_main.sh imagenet-r 0 "0 1 2"
bash scripts/run_main.sh domainnet 0 "0 1 2"
```

Each command uses the corresponding JSON file under `configs/`. Per-seed raw
all-scan results are written to
`logs/ecrlora/<dataset>/t<sessions>/seed<seed>/results.json`. Online
Core-Prior summaries are written under `results/online_eval/<dataset>/`.

Aggregate completed runs with:

```bash
python tools/summarize_runs.py --dataset imagenet-a
```

The script reports population standard deviation (`ddof=0`), matching the
paper tables.

## 5. Reported reference values

The main comparison uses Entropy-Guided Core-Prior Inference for ECR-LoRA and
raw all-scan for the `ECR-LoRA (All-scan)` ablation.

| Dataset | Sessions | Variant | ALast | AAvg |
| --- | ---: | --- | ---: | ---: |
| CIFAR-100 | 10 | ECR-LoRA | 89.22 +/- 0.12 | 93.17 +/- 0.18 |
| ImageNet-R | 10 | ECR-LoRA | 81.24 +/- 0.39 | 85.80 +/- 1.11 |
| ImageNet-A | 10 | ECR-LoRA (All-scan) | 62.29 +/- 1.17 | 70.72 +/- 0.94 |
| ImageNet-A | 10 | ECR-LoRA | 64.18 +/- 1.01 | 71.95 +/- 0.94 |
| DomainNet | 5 | ECR-LoRA | 74.68 +/- 0.01 | 80.20 +/- 0.08 |

Minor numerical variation can arise from GPU architecture and CUDA kernels.
Use the same data manifests, software versions, seeds, and metric definition
when comparing a reproduction with these values.

## 6. Resource and output policy

Task checkpoints are disabled by default. Passing `--save_ckp` stores one
checkpoint after each task; it is unnecessary for reproducing the online
metrics. The benchmark commands require one GPU. Reduce `batch_size` in the
selected config if memory is limited; record that change when reporting a
reproduction.
