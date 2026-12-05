"""Meeting 1: the two classical ways to add Egyptian Mau training examples.

Both functions are yours to write; `uv run synth-train --method oversample` or
`--method augment` uses them.
"""

import os
import random

from PIL import Image
from torchvision import transforms

_MODERATE_TRANSFORM = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ]
)

_STRONG_TRANSFORM = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomAffine(
            degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10
        ),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
    ]
)

_WEAK_TRANSFORM = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    ]
)


def oversample(
    minority_photos: list[str], budget: int, rng: random.Random
) -> list[str]:
    """Choose which Egyptian Mau training photos to repeat.

    Return a list of exactly `budget` names taken from `minority_photos`; names
    may repeat. Repeat the photos as evenly as possible and use `rng` for every
    random choice, so a run can be reproduced from its seed.
    """
    if not minority_photos or budget <= 0:
        return []

    n = len(minority_photos)
    full_repeats = budget // n
    remainder = budget % n

    # Start with each photo repeated full_repeats times
    chosen = list(minority_photos) * full_repeats

    # Select remainder photos using rng so all photos are distributed evenly
    if remainder > 0:
        order = list(minority_photos)
        rng.shuffle(order)
        chosen.extend(order[:remainder])

    rng.shuffle(chosen)
    return chosen


def augment(image: Image.Image) -> Image.Image:
    """Return a randomly transformed copy of one Egyptian Mau training photo.

    The training script calls this every time an added copy is loaded, so each
    epoch sees a new variant. Typical choices are crops, flips, rotations, and
    colour changes from `torchvision.transforms`. Keep the cat recognisable.
    """
    mode = os.environ.get("SYNTHDATA_AUGMENT_MODE", "moderate").lower()
    if mode == "strong":
        return _STRONG_TRANSFORM(image)
    if mode == "weak":
        return _WEAK_TRANSFORM(image)
    return _MODERATE_TRANSFORM(image)
