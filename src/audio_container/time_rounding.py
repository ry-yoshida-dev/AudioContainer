import math
from enum import Enum


class TimeRounding(Enum):
    """
    Conversion of a time in seconds to a sample index.

    A time within ``1e-6`` samples of an index is taken as that index under
    every rounding, so ``0.3`` seconds at 10 Hz is sample 3 even though
    ``0.3 * 10`` evaluates to slightly more than 3.

    Attributes
    ----------
    NEAREST : str
        The nearest index, ties to even.
    FLOOR : str
        The largest index not after the time.
    CEIL : str
        The smallest index not before the time.
    """

    NEAREST = "nearest"
    FLOOR = "floor"
    CEIL = "ceil"

    def sample_index(self, seconds: float, sample_rate: int) -> int:
        """
        Return the sample index of a time.

        Parameters
        ----------
        seconds : float
            Finite time from the first sample.
        sample_rate : int
            Samples per second.

        Returns
        -------
        int
            Index of the sample at `seconds`.

        Raises
        ------
        ValueError
            If `seconds` is NaN or infinite.
        """
        if not math.isfinite(seconds):
            raise ValueError(f"seconds must be finite, got {seconds}")
        position: float = seconds * sample_rate
        nearest: int = round(position)
        if abs(position - nearest) <= 1e-6:
            return nearest
        match self:
            case TimeRounding.NEAREST:
                return nearest
            case TimeRounding.FLOOR:
                return math.floor(position)
            case TimeRounding.CEIL:
                return math.ceil(position)
