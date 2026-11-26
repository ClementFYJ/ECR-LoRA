import os
import yaml
import pickle
import unicodedata
import numpy as np

from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


def _stable_sample_sort(samples):
    """Keep ImageFolder ordering stable across filesystems."""
    return sorted(
        samples,
        key=lambda s: (s[1], unicodedata.normalize('NFC', s[0])),
    )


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
        # load splits from config file
        if not os.path.exists(os.path.join(self.args['data_path'], 'train')) and not os.path.exists(os.path.join(self.args['data_path'], 'test')):
            self.dataset = datasets.ImageFolder(self.args['data_path'], transform=None)
            train_idx, val_idx = split_train_test_idx(self.dataset)
            self.train_file_list = [self.dataset.imgs[i][0] for i in train_idx]
            self.test_file_list = [self.dataset.imgs[i][0] for i in val_idx]
            split_train_test_path(self.args['data_path'], self.dataset.classes, self.train_file_list, self.test_file_list)
            print("Dataset split completed.")

        train_data_config = _stable_sample_sort(datasets.ImageFolder(os.path.join(self.args['data_path'], 'train')).samples)
        test_data_config = _stable_sample_sort(datasets.ImageFolder(os.path.join(self.args['data_path'], 'test')).samples)
        self.train_data = np.array([config[0] for config in train_data_config])
        self.train_targets = np.array([config[1] for config in train_data_config])
        self.test_data = np.array([config[0] for config in test_data_config])
        self.test_targets = np.array([config[1] for config in test_data_config])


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
        # transforms.Resize(256, interpolation=3),
        # warning fix
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224)
    ]
    
    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dir = os.path.join(self.args['data_path'], 'train')
        test_dir = os.path.join(self.args['data_path'], 'test')

        if not os.path.exists(train_dir) and not os.path.exists(test_dir):
            self.dataset = datasets.ImageFolder(self.args['data_path'], transform=None)
            train_idx, val_idx = split_train_test_idx(self.dataset)
            self.train_file_list = [self.dataset.imgs[i][0] for i in train_idx]
            self.test_file_list = [self.dataset.imgs[i][0] for i in val_idx]
            split_train_test_path(self.args['data_path'], self.dataset.classes, self.train_file_list, self.test_file_list)
            print("Dataset split completed.")

        train_data_config = _stable_sample_sort(datasets.ImageFolder(train_dir).samples)
        test_data_config = _stable_sample_sort(datasets.ImageFolder(test_dir).samples)
        self.train_data = np.array([config[0] for config in train_data_config])
        self.train_targets = np.array([config[1] for config in train_data_config])
        self.test_data = np.array([config[0] for config in test_data_config])
        self.test_targets = np.array([config[1] for config in test_data_config])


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

