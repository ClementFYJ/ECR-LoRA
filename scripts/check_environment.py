#!/usr/bin/env python3
import sys

import PIL
import numpy
import scipy
import six
import sklearn
import timm
import torch
import torchvision
import tqdm
import yaml


EXPECTED = {
    "python": "3.8.20",
    "torch": "1.11.0",
    "torchvision": "0.12.0",
    "timm": "0.6.7",
    "numpy": "1.24.3",
    "scipy": "1.10.1",
    "sklearn": "1.3.2",
    "yaml": "6.0.3",
    "PIL": "10.4.0",
    "tqdm": "4.67.3",
    "six": "1.17.0",
    "cuda": "11.3",
}


def main():
    found = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "yaml": yaml.__version__,
        "PIL": PIL.__version__,
        "tqdm": tqdm.__version__,
        "six": six.__version__,
        "cuda": torch.version.cuda,
    }
    mismatches = []
    for name, expected in EXPECTED.items():
        actual = str(found[name])
        print(f"{name:12s} {actual}")
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, found {actual}")
    if mismatches:
        raise SystemExit("\n".join(mismatches))
    print("environment: OK")


if __name__ == "__main__":
    main()
