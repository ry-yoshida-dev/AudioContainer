from enum import Enum

import numpy as np

from .errors import UnsupportedSampleFormatError


class SampleFormat(Enum):
    """
    Data type of the samples and the value range it represents.

    Floating-point samples nominally span ``[-1, 1]``. Integer PCM samples
    span the full range of their type; `IntegerScaling` decides which integer
    corresponds to an amplitude of 1.

    Attributes
    ----------
    FLOAT32 : str
        32-bit floating point.
    FLOAT64 : str
        64-bit floating point.
    INT16 : str
        16-bit signed integer PCM.
    INT32 : str
        32-bit signed integer PCM.
    """

    FLOAT32 = "float32"
    FLOAT64 = "float64"
    INT16 = "int16"
    INT32 = "int32"

    @property
    def is_floating_point(self) -> bool:
        """
        Return whether the format is floating point.

        Returns
        -------
        bool
            ``True`` for `FLOAT32` and `FLOAT64`.
        """
        return self in (SampleFormat.FLOAT32, SampleFormat.FLOAT64)

    @property
    def bit_depth(self) -> int:
        """
        Return the number of bits per sample.

        Returns
        -------
        int
            16, 32 or 64.
        """
        match self:
            case SampleFormat.INT16:
                return 16
            case SampleFormat.FLOAT32 | SampleFormat.INT32:
                return 32
            case SampleFormat.FLOAT64:
                return 64

    @property
    def integer_minimum(self) -> int:
        """
        Return the smallest value of an integer PCM format.

        Returns
        -------
        int
            ``-(2 ** (bit_depth - 1))``.

        Raises
        ------
        UnsupportedSampleFormatError
            If the format is floating point.
        """
        self._require_integer("integer_minimum")
        return -(1 << (self.bit_depth - 1))

    @property
    def integer_maximum(self) -> int:
        """
        Return the largest value of an integer PCM format.

        Returns
        -------
        int
            ``2 ** (bit_depth - 1) - 1``.

        Raises
        ------
        UnsupportedSampleFormatError
            If the format is floating point.
        """
        self._require_integer("integer_maximum")
        return (1 << (self.bit_depth - 1)) - 1

    @property
    def floating_point_maximum(self) -> float:
        """
        Return the largest finite value of a floating-point format.

        Returns
        -------
        float
            About ``3.4e38`` for `FLOAT32` and ``1.8e308`` for `FLOAT64`.

        Raises
        ------
        UnsupportedSampleFormatError
            If the format is integer PCM.
        """
        match self:
            case SampleFormat.FLOAT32:
                return float(np.finfo(np.float32).max)
            case SampleFormat.FLOAT64:
                return float(np.finfo(np.float64).max)
            case SampleFormat.INT16 | SampleFormat.INT32:
                raise UnsupportedSampleFormatError(
                    "floating_point_maximum is defined only for floating-point formats, "
                    + f"got {self.value}"
                )

    @property
    def numpy_dtype(self) -> np.dtype[np.float32 | np.float64 | np.int16 | np.int32]:
        """
        Return the NumPy data type of the format.

        Returns
        -------
        np.dtype[np.float32 | np.float64 | np.int16 | np.int32]
            The matching data type.
        """
        match self:
            case SampleFormat.FLOAT32:
                return np.dtype(np.float32)
            case SampleFormat.FLOAT64:
                return np.dtype(np.float64)
            case SampleFormat.INT16:
                return np.dtype(np.int16)
            case SampleFormat.INT32:
                return np.dtype(np.int32)

    @classmethod
    def from_numpy_dtype(cls, dtype: np.dtype[np.generic]) -> "SampleFormat":
        """
        Return the format of a NumPy data type.

        The byte order is ignored, so big-endian ``>i2`` is `INT16` too.

        Parameters
        ----------
        dtype : np.dtype[np.generic]
            Data type of the samples.

        Returns
        -------
        SampleFormat
            The matching format.

        Raises
        ------
        UnsupportedSampleFormatError
            If no format has this data type.
        """
        native_dtype: np.dtype[np.generic] = dtype.newbyteorder("=")
        for sample_format in cls:
            if sample_format.numpy_dtype == native_dtype:
                return sample_format
        raise UnsupportedSampleFormatError(
            f"Unsupported sample data type {dtype}; "
            + f"expected one of {', '.join(member.value for member in cls)}"
        )

    def _require_integer(self, property_name: str) -> None:
        if self.is_floating_point:
            raise UnsupportedSampleFormatError(
                f"{property_name} is defined only for integer formats, got {self.value}"
            )
