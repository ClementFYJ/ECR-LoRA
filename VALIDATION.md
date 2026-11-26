# Packaging validation

The clean supplementary main model was validated in the reference CPU environment (Python 3.8, PyTorch 1.11, timm 0.6.7). No image datasets or pretrained weights were needed for these checks.

- Actual ECR ViT-B/16 model, two task experts, non-zero adapter weights: cached vs direct All-scan and Core logits have maximum numerical difference 0.0 for both merged/candidate modes; CP predictions are identical. Shared prefix is called exactly once in the combined path; training/unsupported-layout fallback and residual-gamma restoration pass.
- One-stage synthetic CPU training: forward/backward, optimizer, Fisher estimation, consolidation, evaluation, and result writing completed successfully. Synthetic accuracy is not a scientific result.
- All 15 archived source entry-point imports pass in the reference environment after copying the required audit helper. Python syntax compilation and relative manifest-link checks pass.
- All 399 historical configurations were compared with the archived source: only declared data/output path values were changed. Seed-specific launches use their explicit original seed; raw archived config seed fields are preserved. Portable launcher and required mirror/shuffle switches checked in dry-run.
- No model checkpoints, datasets, raw logs, results, or machine-private paths are packaged. The fixed split metadata required to reproduce the dataset partition is included. Original historical full experiments and external benchmark datasets were **not** rerun as part of repository packaging.
