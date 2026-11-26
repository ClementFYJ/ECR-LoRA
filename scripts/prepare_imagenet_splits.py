#!/usr/bin/env python3
"""Prepare ImageNet-A/R train/test directories for baseline loaders."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("imagenet-a", "imagenet-r")


def prepare(dataset, data_root):
    source = data_root / dataset
    target = data_root / "paper-split" / dataset
    if not source.is_dir():
        raise FileNotFoundError(f"Extract {dataset} into {source} first.")

    entries = []
    for split in ("train", "test"):
        manifest = ROOT / "dataloaders" / "splits" / f"{dataset.replace('-', '_')}_{split}.txt"
        for line in manifest.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rel = Path(line)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Invalid split entry: {line}")
            candidates = (source / rel, source / split / rel)
            src = next((path for path in candidates if path.is_file()), None)
            if src is None:
                raise FileNotFoundError(f"Missing {dataset} image: {line}")
            dest = target / split / rel
            if dest.exists() or dest.is_symlink():
                if dest.resolve() != src.resolve():
                    raise FileExistsError(f"Existing split entry differs: {dest}")
            entries.append((src, dest))

    for src, dest in entries:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(os.path.relpath(src, dest.parent))
    print(f"{dataset}: {len(entries)} images linked in {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        prepare(dataset, args.data_root.resolve())


if __name__ == "__main__":
    main()
