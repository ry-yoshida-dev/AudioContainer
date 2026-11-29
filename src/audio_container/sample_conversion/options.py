from dataclasses import dataclass

from .integer_scaling import IntegerScaling
from .out_of_range_policy import OutOfRangePolicy


@dataclass(frozen=True)
class SampleConversionOptions:
    """
    How `AudioContainer.to_sample_format` maps values between formats.

    Attributes
    ----------
    integer_scaling : IntegerScaling
        Integer PCM value of an amplitude of 1.
    out_of_range : OutOfRangePolicy
        Treatment of floating-point samples outside ``[-1, 1]`` converted to
        integer PCM. Values that reach past the largest integer only through
        scaling and rounding, such as 1.0 under `IntegerScaling.POWER_OF_TWO`,
        always saturate.
    """

    integer_scaling: IntegerScaling = IntegerScaling.POWER_OF_TWO
    out_of_range: OutOfRangePolicy = OutOfRangePolicy.CLIP
