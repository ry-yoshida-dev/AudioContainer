from enum import Enum

from ..sample_format import SampleFormat


class IntegerScaling(Enum):
    """
    Integer PCM value that corresponds to an amplitude of 1.

    Attributes
    ----------
    POWER_OF_TWO : str
        ``2 ** (bit_depth - 1)`` (32768 for int16). The most negative integer
        maps exactly to -1, the largest integer to slightly less than 1, and
        integer formats convert to one another by exact powers of two. This
        is the convention of libsndfile and most audio libraries.
    MAXIMUM_VALUE : str
        ``2 ** (bit_depth - 1) - 1`` (32767 for int16). The largest integer
        maps exactly to 1, so the scale is symmetric, and the most negative
        integer maps to slightly less than -1.
    """

    POWER_OF_TWO = "power_of_two"
    MAXIMUM_VALUE = "maximum_value"

    def full_scale(self, sample_format: SampleFormat) -> int:
        """
        Return the sample value of an amplitude of 1 in a format.

        Parameters
        ----------
        sample_format : SampleFormat
            Format of the samples.

        Returns
        -------
        int
            1 for floating-point formats, otherwise the integer this scaling
            assigns to an amplitude of 1.
        """
        if sample_format.is_floating_point:
            return 1
        power_of_two: int = 1 << (sample_format.bit_depth - 1)
        match self:
            case IntegerScaling.POWER_OF_TWO:
                return power_of_two
            case IntegerScaling.MAXIMUM_VALUE:
                return power_of_two - 1
