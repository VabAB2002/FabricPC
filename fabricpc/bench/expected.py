"""Expected scores: what a full run of a row should land near.

Each entry is the mean of a row's headline metric over its first full run
of 10 seeds, with that run's standard error. ``fabricpc.bench.band`` judges
later runs against it. These are our own numbers, not a paper's: they say
"the code still does what it did", not "the method is this good".

To add or renew a family, run it in full (10 seeds, the row's own epochs
and settings, no caps), check it with ``validate``, and copy each row's
mean and SE from its ``summary.json``.
"""

from typing import Dict, Tuple

# Commit 4a3ba05, Colab Tesla T4, JAX 0.10.2, 10 seeds per row. A row that
# ran later, on another commit, is listed in SOURCES below.
SOURCE = "Team 16 full run, Colab T4, 10 seeds, 2026-12-06 (commit 4a3ba05)"

# Smallest allowed miss, by metric, before the reference run's own noise is
# counted (see allowed_miss). Accuracy-like metrics: half a percentage
# point. An error that is itself about 0.01 needs a floor in its own size.
_FLOORS = {"reconstruction_mse": 0.0005}
_DEFAULT_FLOOR = 0.005

# row id: (metric, mean, standard error)
EXPECTED: Dict[str, Tuple[str, float, float]] = {
    "mnist-mlp-spc": ("accuracy", 0.981460, 0.00039),
    "mnist-mlp-epc": ("accuracy", 0.981220, 0.00032),
    "mnist-mlp-backprop": ("accuracy", 0.981050, 0.00032),
    "fashionmnist-mlp-spc": ("accuracy", 0.884410, 0.00114),
    "fashionmnist-mlp-epc": ("accuracy", 0.888760, 0.00095),
    "fashionmnist-mlp-backprop": ("accuracy", 0.888280, 0.00082),
    "mnist-autoencoder-spc": ("reconstruction_mse", 0.015140, 0.00092),
    "mnist-autoencoder-epc": ("reconstruction_mse", 0.010611, 0.00015),
    "mnist-autoencoder-backprop": ("reconstruction_mse", 0.008887, 0.00012),
    "patterns64-hopfield-spc": ("bit_accuracy_p20", 0.952589, 0.00123),
    "patterns64-hopfield-epc": ("bit_accuracy_p20", 0.952924, 0.00119),
    "patterns64-hopfield-backprop": ("bit_accuracy_p20", 0.964364, 0.00098),
    "fashionmnist-continual-spc": ("mean_accuracy", 0.589459, 0.00480),
    "fashionmnist-continual-epc": ("mean_accuracy", 0.574790, 0.00798),
    "fashionmnist-continual-backprop": ("mean_accuracy", 0.574299, 0.00797),
    "mnist-fcresnet8-spc": ("accuracy", 0.922740, 0.00141),
    "mnist-fcresnet8-epc": ("accuracy", 0.929090, 0.00112),
    "mnist-fcresnet8-backprop": ("accuracy", 0.929340, 0.00104),
    "mnist-fcresnet16-spc": ("accuracy", 0.902380, 0.00198),
    "mnist-fcresnet16-epc": ("accuracy", 0.929050, 0.00106),
    "mnist-fcresnet16-backprop": ("accuracy", 0.930080, 0.00100),
    "mnist-fcresnet32-spc": ("accuracy", 0.846640, 0.00224),
    "mnist-fcresnet32-epc": ("accuracy", 0.913620, 0.00210),
    "mnist-fcresnet32-backprop": ("accuracy", 0.926280, 0.00114),
    "mnist-fcresnet64-spc": ("accuracy", 0.829850, 0.00338),
    "mnist-fcresnet64-epc": ("accuracy", 0.882950, 0.00216),
    "mnist-fcresnet64-backprop": ("accuracy", 0.921780, 0.00136),
    "mnist-fcresnet128-spc": ("accuracy", 0.816000, 0.00328),
    "mnist-fcresnet128-epc": ("accuracy", 0.866070, 0.00330),
    "mnist-fcresnet128-backprop": ("accuracy", 0.906580, 0.00207),
}

# Rows whose full run was not the one SOURCE names.
_RUN_128 = "Team 16 full run, Colab T4, 10 seeds, 2026-12-07 (commit b9ec989)"
SOURCES: Dict[str, str] = {
    "mnist-fcresnet128-spc": _RUN_128,
    "mnist-fcresnet128-epc": _RUN_128,
    "mnist-fcresnet128-backprop": _RUN_128,
}


def source_for(row_id: str) -> str:
    """The run a row's expected score came from."""
    return SOURCES.get(row_id, SOURCE)


def allowed_miss(metric: str, se: float) -> float:
    """The floor of a row's band: the metric's own floor, or two standard
    errors of the run that set the expected score when that is more.

    The expected score is a mean of 10 seeds and so is itself uncertain; a
    band tighter than that would fail honest reruns by chance.
    """
    return max(_FLOORS.get(metric, _DEFAULT_FLOOR), round(2.0 * se, 6))
