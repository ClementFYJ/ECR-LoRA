import os
import yaml
import pickle
import unicodedata
import numpy as np

from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import train_test_split

from shutil import move, rmtree


def _stable_sample_sort(samples):
    """Cross-machine deterministic sort for ImageFolder().samples.

    torchvision sorts by raw filename string, which differs across machines
    when filenames have different Unicode normalization (NFC vs NFD) or
    whitespace handling. Re-sort by (class_idx, NFC-normalized path) so the
    sample-to-index mapping is identical on any filesystem.
    """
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


class iCIFAR10(iData):
    use_path = False  # whether to use custom path or not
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
        transforms.Resize(224)
    ]
    
    class_order = np.arange(10).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(10).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10(self.args['data_path'], train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10(self.args['data_path'], train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False  # whether to use custom path or not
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
        # load splits from config file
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


class iDomainNet200(iDomainNet):
    """10S-DomainNet protocol used by prompt/PEFT CL papers.

    DomainNet has 345 classes; several ViT-based CIL papers report
    10S-DomainNet on the 200 most populated classes, split into 10 tasks of
    20 classes.  The original split pickle keeps labels in the 0..344 space,
    so this class filters to the top-200 labels and remaps them to 0..199
    before DataManager applies the task order.
    """

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        super().__init__(args)
        self.class_order = np.arange(200).tolist()

    def download_data(self):
        train_pkl_path = 'dataloaders/splits/domainnet_train.pkl'
        test_pkl_path = 'dataloaders/splits/domainnet_test.pkl'
        if not os.path.exists(train_pkl_path) or not os.path.exists(test_pkl_path):
            raise FileNotFoundError(
                "DomainNet split pickle files are required: "
                "dataloaders/splits/domainnet_train.pkl and domainnet_test.pkl"
            )
        with open(train_pkl_path, 'rb') as f:
            train_data_config = pickle.load(f)
        with open(test_pkl_path, 'rb') as f:
            test_data_config = pickle.load(f)

        train_targets_raw = np.array(train_data_config['targets'])
        test_targets_raw = np.array(test_data_config['targets'])
        all_targets = np.concatenate([train_targets_raw, test_targets_raw])
        counts = np.bincount(all_targets, minlength=345)
        top_classes = np.argsort(-counts)[:200].tolist()
        # Stable tie-break by original class id.
        top_classes = sorted(top_classes, key=lambda c: (-int(counts[c]), int(c)))
        remap = {old: new for new, old in enumerate(top_classes)}

        train_data_raw = np.array(_rebase_paths(train_data_config['data'], self.args.get('data_path', 'data/DomainNet')))
        test_data_raw = np.array(_rebase_paths(test_data_config['data'], self.args.get('data_path', 'data/DomainNet')))
        train_mask = np.isin(train_targets_raw, top_classes)
        test_mask = np.isin(test_targets_raw, top_classes)

        self.train_data = train_data_raw[train_mask]
        self.train_targets = np.array([remap[int(t)] for t in train_targets_raw[train_mask]])
        self.test_data = test_data_raw[test_mask]
        self.test_targets = np.array([remap[int(t)] for t in test_targets_raw[test_mask]])


class iDomainNetCPrompt(iData):
    """Exact DomainNet-200 split used by CPrompt/LoDA-style experiments.

    The official CPrompt split provides 200 remapped labels in train.txt/test.txt
    and includes quickdraw.  We keep those labels and let DataManager apply the
    shuffled task order from the requested seed.
    """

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
    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        self.class_order = np.arange(200).tolist()

    def _split_dir(self):
        configured = self.args.get("cprompt_split_dir") or self.args.get("domainnet_cprompt_split_dir")
        candidates = []
        if configured:
            candidates.append(configured)
        candidates.extend([
            "dataloaders/splits/cprompt_domainnet",
            "/root/CPrompt/data/datautils/domainnet",
        ])
        for candidate in candidates:
            split_dir = os.path.normpath(candidate)
            if os.path.exists(os.path.join(split_dir, "train.txt")) and os.path.exists(os.path.join(split_dir, "test.txt")):
                return split_dir
        raise FileNotFoundError(
            "CPrompt DomainNet split files not found. Expected train.txt and test.txt "
            "under one of: {}".format(candidates)
        )

    def _load_split(self, txt_path):
        root = self.args.get("data_path", "data/DomainNet")
        images, labels = [], []
        with open(txt_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel_path, label = line.split()
                images.append(os.path.join(root, rel_path))
                labels.append(int(label))
        return np.array(images), np.array(labels)

    def download_data(self):
        split_dir = self._split_dir()
        self.train_data, self.train_targets = self._load_split(os.path.join(split_dir, "train.txt"))
        self.test_data, self.test_targets = self._load_split(os.path.join(split_dir, "test.txt"))


class iCUB(iData):
    use_path = True  # whether to use custom path or not
    common_trsf = [transforms.ToTensor()]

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

        official_files = [
            os.path.join(self.args['data_path'], 'images.txt'),
            os.path.join(self.args['data_path'], 'image_class_labels.txt'),
            os.path.join(self.args['data_path'], 'train_test_split.txt'),
        ]
        if all(os.path.exists(p) for p in official_files):
            self._download_official_split()
            return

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

    def _download_official_split(self):
        root = self.args['data_path']
        id_to_relpath = {}
        with open(os.path.join(root, 'images.txt'), 'r') as f:
            for line in f:
                image_id, relpath = line.strip().split(maxsplit=1)
                id_to_relpath[int(image_id)] = relpath

        id_to_label = {}
        with open(os.path.join(root, 'image_class_labels.txt'), 'r') as f:
            for line in f:
                image_id, label = line.strip().split()
                id_to_label[int(image_id)] = int(label) - 1

        train_data, train_targets, test_data, test_targets = [], [], [], []
        with open(os.path.join(root, 'train_test_split.txt'), 'r') as f:
            for line in f:
                image_id_s, is_train_s = line.strip().split()
                image_id = int(image_id_s)
                path = os.path.join(root, 'images', id_to_relpath[image_id])
                label = id_to_label[image_id]
                if int(is_train_s) == 1:
                    train_data.append(path)
                    train_targets.append(label)
                else:
                    test_data.append(path)
                    test_targets.append(label)

        self.train_data = np.array(train_data)
        self.train_targets = np.array(train_targets)
        self.test_data = np.array(test_data)
        self.test_targets = np.array(test_targets)


def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3. / 4., 4. / 3.)
        
        transform = [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            # transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
            # warning fix
            transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())
    
    # return transforms.Compose(t)
    return t


def split_train_test_idx(dataset, test_size=0.2, seed=42):
    labels = [dataset[i][1] for i in range(len(dataset))]
    train_idx, val_idx = train_test_split(
        range(len(dataset)), 
        test_size=test_size, 
        stratify=labels, 
        random_state=seed
    )
    return train_idx, val_idx


def split_train_test_path(data_path, classes, train_list, test_list):
    train_folder = os.path.join(data_path, 'train')
    test_folder = os.path.join(data_path, 'test')

    if os.path.exists(train_folder):
        rmtree(train_folder)
    if os.path.exists(test_folder):
        rmtree(test_folder)
    os.mkdir(train_folder)
    os.mkdir(test_folder)

    for c in classes:
        if not os.path.exists(os.path.join(train_folder, c)):
            os.mkdir(os.path.join(os.path.join(train_folder, c)))
        if not os.path.exists(os.path.join(test_folder, c)):
            os.mkdir(os.path.join(os.path.join(test_folder, c)))
    
    for path in train_list:
        if '\\' in path:
            path = path.replace('\\', '/')
        src = path
        dst = os.path.join(train_folder, '/'.join(path.split('/')[-2:]))
        move(src, dst)

    for path in test_list:
        if '\\' in path:
            path = path.replace('\\', '/')
        src = path
        dst = os.path.join(test_folder, '/'.join(path.split('/')[-2:]))
        move(src, dst)
    
    for c in classes:
        path = os.path.join(data_path, c)
        rmtree(path)
