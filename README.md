# ECR-LoRA

This package contains the training and evaluation code for a class-incremental
LoRA method with an evolving shared core and task-specific residual adapters.

## Shared-prefix inference and additional experiments

The default evaluation implementation now reuses the common Core prefix for
all task-specific Residual passes and for entropy-guided Core-prior inference.
This is an exact within-batch implementation optimization, not an additional
training method and not a learned router. Each Residual suffix is still
computed separately. Set `cache_prefix=False` on the network's inference API
to recover the original direct path. See `tests/test_shared_prefix.py` for
a no-download numerical and prediction-equivalence test.

The `rebuttal/` directory contains the archived additional experiment code,
matched comparator configurations, and a portable experiment index; it also
includes the original paper's component and coefficient-sweep recipes. These
are separated from the default training implementation to preserve their
experimental protocols. See [REPRODUCING.md](REPRODUCING.md) for runnable
commands, exact split preparation, raw/cached timing and the source inventory.

## Environment

Run all commands below from the extracted package root on a Linux system. The
reference environment used for the experiments is:

```text
Python 3.8.20
PyTorch 1.11.0
torchvision 0.12.0
CUDA runtime 11.3
timm 0.6.7
```

Create it with:

```bash
conda env create -f environment.yaml
conda activate ecrlora
```

`environment.yaml` contains the runtime dependencies. `requirements.txt`
records the Python package versions for inspection.

Verify an active environment with:

```bash
python scripts/check_environment.py
```

The benchmark configs use public pretrained ViT-B/16 weights. `timm` downloads
them into the standard Torch cache on the first benchmark run. Internet access
is therefore required for environment creation, data preparation, and the first
benchmark run. The synthetic smoke test does not download model weights.

## Data

The four experiment configs use CIFAR100, ImageNet-A, ImageNet-R, and
DomainNet. Prepare one dataset or all datasets with:

```bash
bash scripts/prepare_data.sh cifar100 data
bash scripts/prepare_data.sh imagenet-a data
bash scripts/prepare_data.sh imagenet-r data
bash scripts/prepare_data.sh domainnet data
bash scripts/prepare_data.sh all data
```

CIFAR100 is downloaded by torchvision when training starts. The other commands
download and extract the public archives. DomainNet is large; the script
downloads the five domains used by the included 5-session split.

ImageNet-A and ImageNet-R use the fixed split manifests included in
`dataloaders/splits/`. These are the stratified 80/20 splits used in the
experiments, generated once with split seed 42. The split is independent of the
training seed. Images remain in the extracted class directories; the loader does
not move, copy, or delete them. An existing equivalent `train/` and `test/`
layout is also accepted and checked against the same manifests.

Expected layout:

```text
data/
  cifar100/
  imagenet-a/
    <class>/
  imagenet-r/
    <class>/
  domainnet/
    clipart/
    infograph/
    painting/
    real/
    sketch/
```

All fixed train/test manifests are included in `dataloaders/splits/`. Check an
existing data directory, including every manifest entry, with:

```bash
python scripts/check_data.py --root data --dataset all
```

## Configs

The main configs contain the best settings used for each benchmark:

| Config | Sessions | Epochs | Rank | LR | Weight decay | lambda_sar | lambda_cer | lambda_mix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `configs/cifar100.json` | 10 | 30 | 10 | 0.03 | 0.0001 | 0.5 | 0.2 | 0.5 |
| `configs/imagenet-a.json` | 10 | 25 | 10 | 0.05 | 0.005 | 1.0 | 0.2 | 0.5 |
| `configs/imagenet-r.json` | 10 | 20 | 10 | 0.05 | 0.0005 | 0.2 | 0.2 | 0.5 |
| `configs/domainnet.json` | 5 | 15 | 30 | 0.04 | 0.0001 | 0.2 | 0.1 | 0.25 |

Each config contains seeds 0, 1, and 2. Use `--seed` to run a subset.

## Run

Run one seed:

```bash
python main.py --config configs/cifar100.json --device 0 --seed 0
python main.py --config configs/imagenet-a.json --device 0 --seed 0
python main.py --config configs/imagenet-r.json --device 0 --seed 0
python main.py --config configs/domainnet.json --device 0 --seed 0
```

Run all three seeds from a config:

```bash
python main.py --config configs/imagenet-a.json --device 0
```

The helper script accepts the dataset name, GPU id, and optional seed list:

```bash
bash scripts/run_main.sh imagenet-a 0 "0 1 2"
```

## Smoke Test

The smoke test uses synthetic data and does not download a dataset:

```bash
bash scripts/run_smoke.sh -1
```

It builds the full model, runs one training epoch, estimates Fisher weights,
and evaluates one incremental task. Use a GPU id instead of `-1` for a faster
check.

## Outputs

Training logs are written under:

```text
logs/ecrlora/<dataset>/t<sessions>/
```

Online evaluation summaries are written under:

```text
results/online_eval/<dataset>/
```

Checkpoints are disabled by default. Add `--save_ckp` when task checkpoints are
needed.

The complete environment, data, three-seed, aggregation, and reference-result
protocol is documented in `REPRODUCIBILITY.md`.

## Files

```text
configs/                 Four benchmark configs and one smoke config
dataloaders/             Dataset loaders and fixed benchmark splits
methods/ecrlora.py        Training losses and continual update
models/vit_ecrlora.py     Shared-core and residual adapters
models/net_ecrlora.py     Network wrapper and merge operations
scripts/                 Data preparation and run helpers
tools/                   Online inference and efficiency utilities
main.py                  Command-line entry point
trainer.py               Continual training driver
```
