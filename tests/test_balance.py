import random
from collections import Counter
from PIL import Image
import pytest

from synthdata.balance import augment, oversample


def test_oversample_length_and_elements():
    photos = [f"Egyptian_Mau_{i}" for i in range(15)]
    budget = 55
    rng = random.Random(42)
    chosen = oversample(photos, budget, rng)

    assert len(chosen) == budget
    assert set(chosen).issubset(set(photos))


def test_oversample_spreads_evenly():
    photos = [f"Egyptian_Mau_{i}" for i in range(15)]
    budget = 55
    rng = random.Random(42)
    chosen = oversample(photos, budget, rng)

    counts = Counter(chosen)
    assert len(counts) == 15
    # 55 = 3 * 15 + 10, so 10 photos appear 4 times and 5 photos appear 3 times
    assert min(counts.values()) == 3
    assert max(counts.values()) == 4
    assert max(counts.values()) - min(counts.values()) <= 1


def test_oversample_reproducibility():
    photos = [f"Egyptian_Mau_{i}" for i in range(15)]
    budget = 55
    chosen1 = oversample(photos, budget, random.Random(123))
    chosen2 = oversample(photos, budget, random.Random(123))
    assert chosen1 == chosen2

    chosen3 = oversample(photos, budget, random.Random(456))
    assert chosen1 != chosen3


def test_augment_returns_pil_image():
    img = Image.new("RGB", (256, 256), color=(100, 150, 200))
    augmented = augment(img)
    assert isinstance(augmented, Image.Image)
    assert augmented.mode == "RGB"
    assert augmented.size[0] > 0 and augmented.size[1] > 0

