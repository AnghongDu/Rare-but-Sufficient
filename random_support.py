"""Random supports matched to an externally supplied selected support."""

import math
import random

import numpy as np


def _first_eight():
    # The first ACDC k=4 controls were draws 49 through 56 of an earlier experiment.
    rng = np.random.Generator(np.random.PCG64(20260823))
    for width, draws in ((1, 8), (2, 8), (3, 32)):
        for _ in range(draws):
            rng.choice(384, width, replace=False)
    return [tuple(sorted(rng.choice(384, 4, replace=False).tolist())) for _ in range(8)]


def sample_supports(selected, *, channels=384, count=512, seed=None):
    """Replay the ACDC k=4 or k=13 panel. Pass a seed for a new random panel."""
    selected = tuple(sorted(selected))
    k = len(selected)
    if not k or len(set(selected)) != k or selected[0] < 0 or selected[-1] >= channels:
        raise ValueError("Expected distinct native indices within the feature width.")
    if not 0 <= count < math.comb(channels, k):
        raise ValueError("Too many distinct controls for this support width.")

    controls = []
    if seed is None:
        if channels != 384 or k not in (4, 13):
            raise ValueError("Provide a seed for a new sampling protocol.")
        seed = 20260902 if k == 4 else 2026090313
        if k == 4:
            controls = [s for s in _first_eight() if s != selected][:count]

    rng = random.Random(seed)
    seen = {selected, *controls}
    while len(controls) < count:
        support = tuple(sorted(rng.sample(range(channels), k)))
        if support not in seen:
            controls.append(support)
            seen.add(support)
    return controls
