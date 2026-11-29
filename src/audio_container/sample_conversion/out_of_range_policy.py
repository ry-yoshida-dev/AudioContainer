from enum import Enum


class OutOfRangePolicy(Enum):
    """
    Treatment of floating-point samples outside ``[-1, 1]`` converted to integer PCM.

    Attributes
    ----------
    CLIP : str
        Saturate them at the smallest or largest integer.
    RAISE : str
        Raise `SampleOverflowError`.
    """

    CLIP = "clip"
    RAISE = "raise"
