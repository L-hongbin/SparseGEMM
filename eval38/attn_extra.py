"""Two additional xhigh tasks for each of the four sparse FP8 attention runs."""

from sparse8 import VARIANTS, COUNTS as ALL_COUNTS

COUNTS = {t: ALL_COUNTS[t] for t in ("lcb", "omni")}


def tag(base):
    if base not in VARIANTS:
        raise ValueError(base)
    return base + "_xhigh_extra"


MODELS = [tag(base) for base in VARIANTS]
