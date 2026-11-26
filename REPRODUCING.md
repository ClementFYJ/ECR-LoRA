# Reproducing ECR-LoRA: paper and additional experiments

The repository root is the original clean supplementary ECR implementation. Its four benchmark configurations retain the submitted scientific hyperparameters and seeds. The inference-only changes reuse the shared prefix in evaluation; the training objective, initialization, optimizer, absorption and reparameterization are unchanged. For historical experiments, `rebuttal/` includes the actual archived configurations and their matching training code snapshots. They are intentionally not merged into a single implementation, which could silently change the original ablations. All code versions can be invoked through one portable runner.

## Main paper and shared-prefix inference

```bash
conda env create -f environment.yaml
conda activate ecrlora
bash scripts/prepare_data.sh imagenet-a data
python main.py --config configs/imagenet-a.json --device 0 --seed 0
python -B tests/test_shared_prefix.py  # no data or pretrained download
```

For a model in evaluation mode, `network.interface(images)` returns All-scan logits using a single shared prefix. For entropy-guided Core-prior (CP), the normal online evaluation and `tools/online_inference.py` use `network.forward_core_and_allscan(images)`. This reuses the same prefix for the Core-only suffix and all task-specific suffixes, computing the Core-only feature once. `cache_prefix=False` restores the direct original path for numerical comparisons. The shared prefix is stored only for the current mini-batch; this is not a persistent sample cache. Interleaved/shared-after-specific layouts and training mode automatically fall back to the original unshared path. Calibration remains the original within-task softmax plus negative normalized entropy with beta 4. Residual scanning still grows with task count: this optimization does not make all experts a single backbone pass.

## Data and split protocols

The root includes the exact original paper ImageNet-A/R fixed 80/20 manifests and DomainNet split metadata. No images or model weights are bundled. Legacy implementations that expect actual `train/` and `test/` directories need the original paper split materialized; the separate PILOT comparison has a different manifest. After downloading and extracting the public datasets into `data/imagenet-a` and `data/imagenet-r`, run:

```bash
python scripts/prepare_rebuttal_data.py --dataset all --split all
```

This creates only filesystem links in `data/paper-split/` and `data/imagenet-*-pilot/` according to the shipped manifests, and verifies every entry. It does not move or modify source images. If using an already split dataset directory, place it at the corresponding path or supply `--data-root`. Linux Git clone/tar extraction is recommended because the historical code snapshots also use relative symlinks for shared split metadata. CIFAR100 is downloaded by the dataset loader; DomainNet requires the original domains described in the README. The historical 80/20 and PILOT protocols should not be combined into one comparison.

## Additional experiment groups

`rebuttal/EXPERIMENTS.json` is the authoritative configuration-to-source index. List IDs with `python rebuttal/reproduce.py --list` (or `--group NAME`). The configuration groups include:

| Group | Experimental purpose |
|---|---|
| `rebuttal_release` | Original-format supplementary reruns, trainable/fixed block weights, E8b, training costs, longer CIFAR/ImageNet-R |
| `cer_rmc_controls` | CER and RMC removal, full-path weighting, random and norm-matched random controls |
| `cer_shuffle_uniform`, `mirror_uniform`, `hardware_4090_controls` | Shuffled/uniform CER weights and mirror SAR controls with matching full-model anchors |
| `fixed_initial_A` | Fixed initial A versus SVD refactorization |
| `orthogonal_rmc` | Orthogonal perturbation RMC control |
| `rmc_alpha`, `no_sar` | RMC perturbation range sensitivity, SAR-off control |
| `long_horizon` | ImageNet-R 20/50 sessions |
| `cllora_matched_cllora` | Matched CL-LoRA and transferable CP, including horizons and training cost |
| `cllora_matched_ewclora`, `cllora_matched_inflora`, `cllora_matched_sdlora` | Archived comparator configurations and training implementations |
| `matched_pilot`, `cllora_pilot_*`, `cllora_official` | Separate dataset and external implementation controls |
| `fast_training`, `july_rerun`, `august_rerun` | Frozen implementation checks and earlier-version reproduction (not the root default) |
| `paper_lambda_sensitivity_2datasets` | Archived Figure A1 three-seed coefficient sweep; retains individual original configs |
| `paper_*` | Archived original component, rank, Fisher/SAR and core/residual split configurations |

All files are recipes or executable code, not experimental logs. Included configurations have not all been rerun after packaging; some were originally planned or failed, and historical archives may differ from the final supplementary implementation. Use the matching code snapshot for claims about those recipes. Original scientific hyperparameters and seed lists are retained, with machine/output paths translated to relative portable paths. The launcher adds the necessary mirror/shuffle environment switches. Commands below demonstrate one run; use the individual seed-suffixed recipe or override `--seed` only deliberately.

```bash
# Full matched anchor and norm-matched random perturbation
python rebuttal/reproduce.py cer_rmc_controls/imagenet-a_full_s0 --device 0 --seed 0 --save-checkpoints
python rebuttal/reproduce.py cer_rmc_controls/imagenet-a_norm_matched_random_s0 --device 0 --seed 0 --save-checkpoints
# Fixed reading factor control
python rebuttal/reproduce.py fixed_initial_A/imagenet-a_fixed_initial_a_s0 --device 0 --seed 0
# Same CP on CL-LoRA
python rebuttal/reproduce.py cllora_matched_cllora/imagenet-a_cp_s0 --device 0
# Long sequence
python rebuttal/reproduce.py long_horizon/imagenet-r_t50_full_s0 --device 0 --seed 0 --save-checkpoints
# Reproduce a configuration without starting training
python rebuttal/reproduce.py hardware_4090_controls/imagenet-r_mirror_l0.2_4090_s0 --dry-run
```

Pass `--output-root` to separate repeated experiments. Exact effective configs from newly executed runs are saved under that output directory. Legacy scripts may also create `logs/` in their working directory; all generated data, checkpoints, logs and results are ignored by Git. The original mirror comparison selected lambda from seed-0 All-scan Final before running seeds 1/2; `rebuttal/select_mirror.py` computes that rule from newly generated JSON, rather than silently embedding a selection from a different run.

## Timing and exact shared-prefix check

Checkpoints are generated by training with `--save-checkpoints` (or root `--save_ckp`). Use the original benchmark scripts through the frozen `rebuttal_release` or matched CL-LoRA snapshot, not the root's now-default cached All-scan function when measuring raw latency:

```bash
python rebuttal/reproduce.py rebuttal_release/imagenet-r_bw_on --device 0 --seed 0 \
  --benchmark e5 --checkpoint /path/to/task_9.pth --tasks 10
python rebuttal/reproduce.py rebuttal_release/imagenet-r_bw_on --device 0 --seed 0 \
  --benchmark paired --checkpoint /path/to/task_9.pth --tasks 10
python rebuttal/reproduce.py rebuttal_release/imagenet-a_bw_on --device 0 --seed 0 \
  --benchmark residual-merge --checkpoint /path/to/task_9.pth --tasks 10
python rebuttal/reproduce.py rebuttal_release/imagenet-r_e6 --device 0 --seed 0 --measure-training
```

The E5 scripts compare raw/cached All-scan and CP with real test-batch equivalence before timing; the paired and batch-size-one variants retain the exact archived timing logic. The residual merge script is the separate lossy mean/sum single-pass control, not the default ECR inference path. The training peak wrapper records elapsed time and allocator peaks. To reproduce timings, use a physically isolated GPU, matching environment/batch and checkpoint; results from shared GPUs are not isolated latency measurements.

## Source provenance

`SOURCE_MANIFEST.json` records the archived source name and SHA-256 of each selected file. It is not a log or result database. Root additions are the shared-prefix inference path, compact reproduction launcher, data materialization helper, and tests. Historical snapshots keep their own implementation, including the original direct evaluation, and only shared manifests are deduplicated. Original lower-level comparator license files are retained in each corresponding snapshot. The added baseline directory preserves upstream implementations and their licenses; its README describes the separate runtime environment and configuration files.
