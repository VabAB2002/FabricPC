"""Numbers as text, without rounding a small score away.

Four decimals suit an accuracy (0.9812) and erase a reconstruction error
(0.0089 ± 0.0001, or 0.0000 for its spread). These helpers add decimals
only when a number is too small to show its leading digits otherwise, so
the usual scores print exactly as before.
"""

import math

MAX_DECIMALS = 10  # smaller than this prints in scientific notation


def decimals_for(x, digits: int = 4, sig: int = 3) -> int:
    """Decimals that show ``sig`` leading digits of ``x``, at least ``digits``."""
    if not isinstance(x, (int, float)) or not math.isfinite(x) or x == 0:
        return digits
    return max(digits, math.ceil(-math.log10(abs(x))) + sig - 1)


def fmt_num(x, digits: int = 4, sig: int = 3, *, sign: bool = False, decimals=None):
    """``x`` with ``digits`` decimals, or more when it is small; "-" for None.

    ``decimals`` fixes the count (to line up a mean with its spread).
    """
    if not isinstance(x, (int, float)):
        return "-"
    plus = "+" if sign else ""
    if not math.isfinite(x):
        return f"{x:{plus}.{digits}f}"
    if abs(x) >= 1000:
        return f"{x:{plus},.1f}"
    d = decimals if decimals is not None else decimals_for(x, digits, sig)
    if d > MAX_DECIMALS:
        return f"{x:{plus}.{sig - 1}e}"
    return f"{x:{plus}.{d}f}"


def spread_decimals(mean, se) -> int:
    """One count of decimals for a mean and its spread.

    Four, unless the spread is too small to read in four (0.0006 reads
    fine, 0.00012 does not); then enough to show two digits of it.
    """
    if not se:
        return decimals_for(mean)
    return 4 if abs(se) >= 5e-4 else decimals_for(se, 4, sig=2)
