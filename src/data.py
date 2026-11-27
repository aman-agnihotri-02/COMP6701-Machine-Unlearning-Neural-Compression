"""MNIST loading from the raw IDX files, fixed splits and forget/retain indices.

Index arrays are saved to indices/ on first use and checked against the saved copy afterwards.
"""
import gzip
import hashlib
import urllib.request

import numpy as np

from .config import DATA_DIR, INDEX_DIR

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_mnist():
    """Download the four MNIST IDX files (if missing) and verify their MD5 checksums."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname, md5 in FILES.values():
        path = DATA_DIR / fname
        if path.exists() and _md5(path) == md5:
            continue
        last_err = None
        for mirror in MIRRORS:
            try:
                urllib.request.urlretrieve(mirror + fname, path)
                if _md5(path) == md5:
                    break
                last_err = RuntimeError(f"checksum mismatch for {fname} from {mirror}")
            except OSError as e:
                last_err = e
        else:
            raise RuntimeError(f"could not download {fname}: {last_err}")


def parse_idx(path):
    """Parse a gzipped IDX file into a NumPy array (unsigned-byte data only)."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    zero, dtype_code, ndim = raw[0] << 8 | raw[1], raw[2], raw[3]
    if zero != 0 or dtype_code != 0x08:
        raise ValueError(f"{path}: not an unsigned-byte IDX file")
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist():
    """Return official MNIST arrays: images flattened to 784 and scaled to [0, 1]."""
    download_mnist()
    arrays = {k: parse_idx(DATA_DIR / fname) for k, (fname, _) in FILES.items()}
    x_train = arrays["train_images"].reshape(-1, 784).astype(np.float32) / 255.0
    x_test = arrays["test_images"].reshape(-1, 784).astype(np.float32) / 255.0
    return x_train, arrays["train_labels"].astype(np.int64), x_test, arrays["test_labels"].astype(np.int64)


def _saved(name, arr):
    """Save arr to indices/<name>.npy, or check it matches the copy already saved."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    path = INDEX_DIR / f"{name}.npy"
    if path.exists():
        saved = np.load(path)
        if not np.array_equal(saved, arr):
            raise RuntimeError(f"{path} does not match the regenerated indices")
        return saved
    np.save(path, arr)
    return arr


def split_indices(cfg):
    """Fixed split of the official 60k training images into train and validation.

    train_idx is left unsorted so that a prefix of it is a random subset (data.n_train < 50000).
    """
    d = cfg["data"]
    perm = np.random.default_rng(d["split_seed"]).permutation(d["n_official_train"])
    val_idx = _saved("split_val_idx", np.sort(perm[: d["n_val"]]))
    train_idx = _saved("split_train_idx", perm[d["n_val"]:])
    return train_idx[: d["n_train"]], val_idx


def forget_indices(n_train, n_forget, seed):
    """Random forget set (positions into the training set) for a given seed."""
    rng = np.random.default_rng([seed, 2, n_forget])
    idx = np.sort(rng.choice(n_train, size=n_forget, replace=False))
    return _saved(f"forget_idx_{n_forget}_{seed}", idx)


def class_forget_indices(y_train, digit):
    """All training positions of one digit (class-level extension)."""
    return _saved(f"forget_idx_class{digit}", np.flatnonzero(y_train == digit))


def retain_indices(n_train, forget_idx):
    retain = np.setdiff1d(np.arange(n_train), forget_idx)
    assert np.intersect1d(retain, forget_idx).size == 0
    assert retain.size + forget_idx.size == n_train
    return retain


class MNISTSplits:
    """Train / validation / test arrays under the fixed split."""

    def __init__(self, cfg):
        x_all, y_all, x_test, y_test = load_mnist()
        train_idx, val_idx = split_indices(cfg)
        assert np.intersect1d(train_idx, val_idx).size == 0
        self.x_train, self.y_train = x_all[train_idx], y_all[train_idx]
        self.x_val, self.y_val = x_all[val_idx], y_all[val_idx]
        self.x_test, self.y_test = x_test, y_test
        self.n_train = len(train_idx)
