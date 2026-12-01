"""Tests for the MNIST loader (SFR-007, TC-U15-1 / TC-S-007).

The real dataset is not downloaded here: ``tfds.load`` is swapped for a tiny
in-memory dataset with the same shape (28x28x1 uint8 images, int labels), so
the test checks our loader code, not the network.
"""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from fabricpc.bench.definitions import mnist  # noqa: E402


def _fake_split(n=10):
    images = np.arange(n * 28 * 28, dtype=np.int64).reshape(n, 28, 28, 1) % 256
    labels = np.arange(n, dtype=np.int64) % 10
    return tf.data.Dataset.from_tensor_slices((images.astype(np.uint8), labels))


@pytest.fixture
def fake_tfds(monkeypatch):
    calls = []

    def fake_load(name, split, as_supervised, **kwargs):
        calls.append({"name": name, "split": split, "as_supervised": as_supervised, **kwargs})
        return _fake_split()

    monkeypatch.setattr(mnist.tfds, "load", fake_load)
    return calls


def test_loader_asks_tfds_for_the_pinned_mnist_splits_without_downloading(fake_tfds):
    mnist.load_mnist(batch_size=4, train=True, seed=0)
    mnist.load_mnist(batch_size=4, train=False)
    assert [c["name"] for c in fake_tfds] == ["mnist:3.0.1", "mnist:3.0.1"]
    assert [c["split"] for c in fake_tfds] == ["train", "test"]
    assert all(c["as_supervised"] for c in fake_tfds)
    assert all(c.get("download") is False for c in fake_tfds)


def test_batches_are_flat_normalized_float_images_with_their_labels(fake_tfds):
    loader = mnist.load_mnist(batch_size=4, train=False)
    assert len(loader) == 3  # 10 examples in batches of 4: 4, 4, 2
    batches = list(loader)
    assert [b[0].shape for b in batches] == [(4, 784), (4, 784), (2, 784)]
    images, labels = batches[0]
    assert images.dtype == np.float32
    raw = np.arange(4 * 784).reshape(4, 784) % 256
    expected = (raw.astype(np.float32) / 255.0 - 0.1307) / 0.3081
    np.testing.assert_allclose(images, expected, rtol=1e-6)
    assert labels.tolist() == [0, 1, 2, 3]  # test split is not shuffled


def test_training_order_is_shuffled_the_same_way_for_the_same_seed(fake_tfds):
    def first_labels(seed):
        loader = mnist.load_mnist(batch_size=10, train=True, seed=seed)
        return next(iter(loader))[1].tolist()

    order = first_labels(seed=7)
    assert sorted(order) == list(range(10))  # nothing lost or duplicated
    assert first_labels(seed=7) == order  # same seed, same order
