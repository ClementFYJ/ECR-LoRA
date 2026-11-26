import os
import yaml
import pickle
import numpy as np

from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


_SPLIT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")
_IMAGEFOLDER_SPLIT_SIZES = {
    "imagenet-a": {"train": 6000, "test": 1500},
    "imagenet-r": {"train": 24000, "test": 6000},
}


def _read_imagefolder_manifest(dataset_name, split):
    filename = f"{dataset_name.replace('-', '_')}_{split}.txt"
    manifest_path = os.path.join(_SPLIT_ROOT, filename)
    entries = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            parts = entry.split("/")
            if (
                os.path.isabs(entry)
                or len(parts) < 2
                or any(part in {"", ".", ".."} for part in parts)
            ):
                raise RuntimeError(
                    f"Invalid path in {manifest_path}:{line_number}: {entry}"
                )
            entries.append(entry)
    if len(entries) != len(set(entries)):
        raise RuntimeError(f"Duplicate paths in {manifest_path}")
    return entries


def _load_fixed_imagefolder_split(data_path, dataset_name, expected_classes):
    train_entries = _read_imagefolder_manifest(dataset_name, "train")
    test_entries = _read_imagefolder_manifest(dataset_name, "test")
    expected_sizes = _IMAGEFOLDER_SPLIT_SIZES[dataset_name]
    if (
        len(train_entries) != expected_sizes["train"]
        or len(test_entries) != expected_sizes["test"]
    ):
        raise RuntimeError(
            f"{dataset_name}: expected {expected_sizes['train']}/"
            f"{expected_sizes['test']} train/test manifest entries, found "
            f"{len(train_entries)}/{len(test_entries)}"
        )
    overlap = set(train_entries).intersection(test_entries)
    if overlap:
        raise RuntimeError(
            f"{dataset_name}: train/test manifests overlap on {len(overlap)} files"
        )

    classes = sorted(
        {entry.split("/", 1)[0] for entry in train_entries + test_entries}
    )
    if len(classes) != expected_classes:
        raise RuntimeError(
            f"{dataset_name}: expected {expected_classes} classes in manifests, "
            f"found {len(classes)}"
        )
    class_to_idx = {name: index for index, name in enumerate(classes)}

    data_path = os.path.abspath(os.path.expanduser(data_path))
    train_dir = os.path.join(data_path, "train")
    test_dir = os.path.join(data_path, "test")
    has_train = os.path.isdir(train_dir)
    has_test = os.path.isdir(test_dir)
    if has_train != has_test:
        raise RuntimeError(
            f"{dataset_name}: incomplete split layout under {data_path}; "
            "both train/ and test/ must exist, or neither"
        )

    split_roots = (
        {"train": train_dir, "test": test_dir}
        if has_train
        else {"train": data_path, "test": data_path}
    )

    def resolve(entries, split):
        paths = []
        targets = []
        missing = []
        for entry in entries:
            parts = entry.split("/")
            path = os.path.join(split_roots[split], *parts)
            if not os.path.isfile(path):
                if len(missing) < 5:
                    missing.append(path)
                continue
            paths.append(path)
            targets.append(class_to_idx[parts[0]])
        if missing:
            details = "\n".join(f"  {path}" for path in missing)
            raise FileNotFoundError(
                f"{dataset_name}: files required by the {split} manifest are "
                f"missing:\n{details}"
            )
        return np.asarray(paths), np.asarray(targets, dtype=np.int64)

    train_data, train_targets = resolve(train_entries, "train")
    test_data, test_targets = resolve(test_entries, "test")
    return train_data, train_targets, test_data, test_targets


def _rebase_paths(paths, data_path):
    """Rewrite split-file paths to the configured DomainNet root."""
    data_path = os.path.normpath(data_path)
    rebased = []
    for path in paths:
        norm = os.path.normpath(path)
        parts = norm.split(os.sep)
        lower_parts = [p.lower() for p in parts]
        if "domainnet" in lower_parts:
            idx = lower_parts.index("domainnet")
            tail = parts[idx + 1:]
            rebased.append(os.path.join(data_path, *tail))
        else:
            rebased.append(path)
    return rebased


class iData(object):
    common_trsf = []
    train_trsf = []
    test_trsf = []
    class_order = None


class iToyCIL(iData):
    use_path = False
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ]
    train_trsf = [transforms.Resize(224)]
    test_trsf = [transforms.Resize(224)]

    def __init__(self, args):
        self.args = args
        self.num_classes = int(args.get("toy_num_classes", 20))
        self.train_per_class = int(args.get("toy_train_per_class", 2))
        self.test_per_class = int(args.get("toy_test_per_class", 1))
        self.image_size = int(args.get("toy_image_size", 32))
        self.class_order = np.arange(self.num_classes).tolist()

    def _make_split(self, per_class, seed_offset):
        rng = np.random.default_rng(int(self.args.get("seed", 0)) + seed_offset)
        images, targets = [], []
        for class_id in range(self.num_classes):
            base = (class_id * 13) % 255
            for _ in range(per_class):
                image = rng.integers(
                    low=0,
                    high=32,
                    size=(self.image_size, self.image_size, 3),
                    dtype=np.uint8,
                )
                image = np.clip(image + base, 0, 255).astype(np.uint8)
                images.append(image)
                targets.append(class_id)
        return np.stack(images), np.asarray(targets)

    def download_data(self):
        self.train_data, self.train_targets = self._make_split(self.train_per_class, 0)
        self.test_data, self.test_targets = self._make_split(self.test_per_class, 1000)


class iCIFAR100(iData):
    use_path = False
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)
        ),
    ]

    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]

    test_trsf = [
        transforms.Resize(224),
    ]
    
    class_order = np.arange(100).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(100).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100(self.args['data_path'], train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(self.args['data_path'], train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iIMAGENET_R(iData):
    use_path = True
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)
        ),
    ]

    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip()
    ]

    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224)
    ]
    
    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        (
            self.train_data,
            self.train_targets,
            self.test_data,
            self.test_targets,
        ) = _load_fixed_imagefolder_split(
            self.args["data_path"],
            "imagenet-r",
            expected_classes=200,
        )


class iIMAGENET_A(iData):
    use_path = True
    common_trsf = [
        transforms.ToTensor()
    ]

    train_trsf = [
            transforms.RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(3./4., 4./3.)),
            transforms.RandomHorizontalFlip(p=0.5)
    ]

    test_trsf = [
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224)
    ]
    
    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        (
            self.train_data,
            self.train_targets,
            self.test_data,
            self.test_targets,
        ) = _load_fixed_imagefolder_split(
            self.args["data_path"],
            "imagenet-a",
            expected_classes=200,
        )


class iOmniBenchmark1K(iData):
    """Official CaRE OmniBenchmark-1K ImageFolder layout.

    The class names are mapped by torchvision's sorted ImageFolder order, as in
    the CaRE release.  Task order is applied later by DataManager using the
    configured shuffle seed, which keeps B0/B100 splits exactly aligned with
    the official seed-1993 protocol.
    """

    use_path = True
    common_trsf = [transforms.ToTensor()]
    train_trsf = [
        transforms.RandomResizedCrop(
            224,
            scale=(0.05, 1.0),
            ratio=(3.0 / 4.0, 4.0 / 3.0),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    test_trsf = [
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
    ]
    class_order = np.arange(1000).tolist()

    def __init__(self, args):
        self.args = args
        self.class_order = np.arange(1000).tolist()

    def download_data(self):
        root = os.path.abspath(os.path.expanduser(self.args["data_path"]))
        train_dataset = datasets.ImageFolder(os.path.join(root, "train"))
        test_dataset = datasets.ImageFolder(os.path.join(root, "test"))
        if train_dataset.classes != test_dataset.classes:
            raise RuntimeError(
                "OmniBenchmark-1K train/test class directories do not match"
            )
        if len(train_dataset.classes) != 1000:
            raise RuntimeError(
                "OmniBenchmark-1K requires exactly 1000 class directories; "
                f"found {len(train_dataset.classes)}"
            )
        self.train_data = np.asarray([path for path, _ in train_dataset.imgs])
        self.train_targets = np.asarray(
            [target for _, target in train_dataset.imgs], dtype=np.int64
        )
        self.test_data = np.asarray([path for path, _ in test_dataset.imgs])
        self.test_targets = np.asarray(
            [target for _, target in test_dataset.imgs], dtype=np.int64
        )


class iDomainNet(iData):
    use_path = True
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
    ]

    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]

    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]

    class_order = np.arange(345).tolist()
    
    def __init__(self, args):
        self.args = args
        class_order = np.arange(345).tolist()
        self.class_order = class_order
        self.domain_names = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch", ]

    def download_data(self):
        train_pkl_path = 'dataloaders/splits/domainnet_train.pkl'
        train_yaml_path = 'dataloaders/splits/domainnet_train.yaml'
        if os.path.exists(train_pkl_path):
            with open(train_pkl_path, 'rb') as f:
                train_data_config = pickle.load(f)
        else:
            with open(train_yaml_path, 'r') as f:
                train_data_config = yaml.load(f, Loader=yaml.Loader)
            with open(train_pkl_path, 'wb') as f:
                pickle.dump(train_data_config, f)
        
        test_pkl_path = 'dataloaders/splits/domainnet_test.pkl'
        test_yaml_path = 'dataloaders/splits/domainnet_test.yaml'
        if os.path.exists(test_pkl_path):
            with open(test_pkl_path, 'rb') as f:
                test_data_config = pickle.load(f)
        else:
            with open(test_yaml_path, 'r') as f:
                test_data_config = yaml.load(f, Loader=yaml.Loader)
            with open(test_pkl_path, 'wb') as f:
                pickle.dump(test_data_config, f)

        self.train_data = np.array(_rebase_paths(train_data_config['data'], self.args.get('data_path', 'data/DomainNet')))
        self.train_targets = np.array(train_data_config['targets'])
        self.test_data = np.array(_rebase_paths(test_data_config['data'], self.args.get('data_path', 'data/DomainNet')))
        self.test_targets = np.array(test_data_config['targets'])
