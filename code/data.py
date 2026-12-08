"""CIFAR-10 loading (binary version) without torchvision.

The binary archive is used so that no pickle file has to be opened.
"""
import hashlib
import os
import tarfile
import urllib.request

import numpy as np

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
FOLDER = "cifar-10-batches-bin"


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_cifar10(root):
    """Download and unpack CIFAR-10 into `root` if it is not there yet."""
    os.makedirs(root, exist_ok=True)
    if os.path.isdir(os.path.join(root, FOLDER)):
        return
    archive = os.path.join(root, "cifar-10-binary.tar.gz")
    if not os.path.exists(archive):
        print(f"downloading {URL} ...")
        urllib.request.urlretrieve(URL, archive)
    if _md5(archive) != MD5:
        raise RuntimeError("CIFAR-10 archive failed the md5 check")
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers()
                   if m.isfile() and m.name.startswith(FOLDER + "/") and ".." not in m.name]
        tar.extractall(root, members=members)


def _read(path):
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, 3073)
    return raw[:, 1:].reshape(-1, 3, 32, 32), raw[:, 0]


def load_cifar10(root):
    """Return (train_images, test_images) as uint8 arrays of shape N x 3 x 32 x 32.

    The original class labels are discarded on purpose: every experiment
    reassigns labels at random, so the image content carries no label
    information.
    """
    d = os.path.join(root, FOLDER)
    train = np.concatenate([_read(os.path.join(d, f"data_batch_{i}.bin"))[0] for i in range(1, 6)])
    test = _read(os.path.join(d, "test_batch.bin"))[0]
    return train, test


def synthetic_images(n, seed=0):
    """Smooth random images, only for smoke tests when CIFAR-10 is not available."""
    rng = np.random.default_rng(seed)
    low = rng.random((n, 3, 4, 4)).repeat(8, axis=2).repeat(8, axis=3)
    x = 0.7 * low + 0.3 * rng.random((n, 3, 32, 32))
    return (x * 255).astype(np.uint8)
