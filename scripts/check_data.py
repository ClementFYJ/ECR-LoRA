#!/usr/bin/env python3
import argparse
import pickle
from collections import Counter
from pathlib import Path


DATASETS = ("cifar100", "imagenet-a", "imagenet-r", "domainnet")
REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_ROOT = REPO_ROOT / "dataloaders" / "splits"
IMAGEFOLDER_SPECS = {
    "imagenet-a": {"classes": 200, "train": 6000, "test": 1500},
    "imagenet-r": {"classes": 200, "train": 24000, "test": 6000},
}


def read_manifest(name, split):
    path = SPLIT_ROOT / f"{name.replace('-', '_')}_{split}.txt"
    entries = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            parts = entry.split("/")
            if (
                Path(entry).is_absolute()
                or len(parts) < 2
                or any(part in {"", ".", ".."} for part in parts)
            ):
                raise RuntimeError(f"Invalid path in {path}:{line_number}: {entry}")
            entries.append(entry)
    if len(entries) != len(set(entries)):
        raise RuntimeError(f"Duplicate paths in {path}")
    return set(entries)


def image_paths(root):
    return {
        path.relative_to(root).as_posix()
        for path in root.glob("*/*")
        if path.is_file()
    }


def describe_difference(name, split, expected, actual):
    missing = sorted(expected - actual)[:5]
    extra = sorted(actual - expected)[:5]
    lines = [
        f"{name}/{split}: data does not match the included fixed manifest",
        f"expected={len(expected)}, found={len(actual)}",
    ]
    if missing:
        lines.append("missing:\n" + "\n".join(f"  {item}" for item in missing))
    if extra:
        lines.append("unexpected:\n" + "\n".join(f"  {item}" for item in extra))
    raise RuntimeError("\n".join(lines))


def check_imagefolder(data_root, name):
    spec = IMAGEFOLDER_SPECS[name]
    root = data_root / name
    if not root.is_dir():
        raise FileNotFoundError(root)

    train_entries = read_manifest(name, "train")
    test_entries = read_manifest(name, "test")
    overlap = train_entries & test_entries
    if overlap:
        raise RuntimeError(f"{name}: train/test manifests overlap on {len(overlap)} files")
    if len(train_entries) != spec["train"] or len(test_entries) != spec["test"]:
        raise RuntimeError(
            f"{name}: manifest size mismatch; expected "
            f"{spec['train']}/{spec['test']}, found "
            f"{len(train_entries)}/{len(test_entries)}"
        )

    train_classes = {entry.split("/", 1)[0] for entry in train_entries}
    test_classes = {entry.split("/", 1)[0] for entry in test_entries}
    if (
        len(train_classes) != spec["classes"]
        or len(test_classes) != spec["classes"]
        or train_classes != test_classes
    ):
        raise RuntimeError(f"{name}: manifest class sets are inconsistent")

    train_dir = root / "train"
    test_dir = root / "test"
    has_train = train_dir.is_dir()
    has_test = test_dir.is_dir()
    if has_train != has_test:
        raise RuntimeError(
            f"{name}: incomplete split layout; both train/ and test/ must exist, "
            "or neither"
        )

    if has_train:
        actual_train = image_paths(train_dir)
        actual_test = image_paths(test_dir)
        if actual_train != train_entries:
            describe_difference(name, "train", train_entries, actual_train)
        if actual_test != test_entries:
            describe_difference(name, "test", test_entries, actual_test)
        layout = "train/test"
    else:
        actual = image_paths(root)
        expected = train_entries | test_entries
        if actual != expected:
            describe_difference(name, "raw", expected, actual)
        layout = "raw"

    print(
        f"{name}: {len(train_entries)} train, {len(test_entries)} test, "
        f"{spec['classes']} classes ({layout} layout; fixed manifests)"
    )


def split_relative_path(path):
    parts = Path(path).parts
    lower = [part.lower() for part in parts]
    index = lower.index("domainnet")
    return Path(*parts[index + 1 :])


def check_domainnet(data_root):
    root = data_root / "domainnet"
    counts = Counter()
    missing = []

    for split in ("train", "test"):
        split_path = SPLIT_ROOT / f"domainnet_{split}.pkl"
        with split_path.open("rb") as handle:
            payload = pickle.load(handle)
        if len(payload["data"]) != len(payload["targets"]):
            raise RuntimeError(f"{split_path}: data/target length mismatch")
        counts[split] = len(payload["data"])
        for item in payload["data"]:
            path = root / split_relative_path(item)
            if not path.is_file():
                missing.append(path)
                if len(missing) == 10:
                    break
        if missing:
            break

    if missing:
        detail = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"DomainNet files are missing:\n{detail}")
    print(
        "domainnet: "
        f"{counts['train']} train, {counts['test']} test, 345 classes"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "all"),
        default="all",
    )
    args = parser.parse_args()
    selected = DATASETS if args.dataset == "all" else (args.dataset,)

    for dataset in selected:
        if dataset == "cifar100":
            print("cifar100: checked by torchvision during loading")
        elif dataset == "imagenet-a":
            check_imagefolder(args.root, dataset)
        elif dataset == "imagenet-r":
            check_imagefolder(args.root, dataset)
        else:
            check_domainnet(args.root)


if __name__ == "__main__":
    main()
