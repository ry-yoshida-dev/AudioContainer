from __future__ import annotations

from typing import TYPE_CHECKING, override

import numpy as np
from numpy.typing import NDArray

from ..container import AudioContainer
from ..errors import UnsupportedSampleTypeError
from ..padding_mode import PaddingMode
from ..resampling import PolyphaseResampler
from ..sample_format import SampleFormat
from ..types import NumpySamples

if TYPE_CHECKING:
    import torch

    from ..tensor.container import TensorAudioContainer


class NumpyAudioContainer(AudioContainer[NumpySamples]):
    """
    Audio held in a NumPy array of shape ``(channels, samples)``.

    Attributes
    ----------
    samples : NumpySamples
        Samples of shape ``(channels, samples)`` in a `SampleFormat` data type.
    sample_rate : int
        Samples per second per channel.
    """

    @override
    def __post_init__(self) -> None:
        """
        Validate the array type, the sample rate and the samples.

        Raises
        ------
        UnsupportedSampleTypeError
            If `samples` is not exactly a NumPy array, such as an `np.matrix`
            or a masked array, whose indexing and reductions differ.
        TypeError
            If `sample_rate` is not an `int`.
        ValueError
            If `sample_rate` is not positive.
        AudioShapeError
            If `samples` is not 2-D or has no channels.
        UnsupportedSampleFormatError
            If no `SampleFormat` has the data type of `samples`.
        """
        if type(self.samples) is not np.ndarray:
            raise UnsupportedSampleTypeError(
                f"samples must be a NumPy array, got {type(self.samples).__name__}; "
                + "convert it with np.asarray first"
            )
        super().__post_init__()

    @property
    @override
    def channel_count(self) -> int:
        return int(self.samples.shape[0])

    @property
    @override
    def sample_count(self) -> int:
        return int(self.samples.shape[1])

    @property
    @override
    def sample_format(self) -> SampleFormat:
        return SampleFormat.from_numpy_dtype(self.samples.dtype)

    @override
    def to_numpy(self) -> NumpyAudioContainer:
        return self

    @override
    def to_tensor(self, device: torch.device | None = None) -> TensorAudioContainer:
        """
        Return the audio as a torch container.

        The tensor is a copy, so it never shares memory with `samples`.

        Parameters
        ----------
        device : torch.device | None, optional
            Device of the returned tensor; ``None`` places it on the CPU.

        Returns
        -------
        TensorAudioContainer
            Container with the same samples, format and sample rate.

        Raises
        ------
        ModuleNotFoundError
            If torch is not installed.
        """
        from ..tensor import TensorAudioContainer

        return TensorAudioContainer.from_numpy(self, device)

    @override
    @staticmethod
    def _dimension_count(samples: NumpySamples) -> int:
        return samples.ndim

    @override
    @staticmethod
    def _transpose(samples: NumpySamples) -> NumpySamples:
        return samples.T

    @override
    @staticmethod
    def _insert_channel_axis(samples: NumpySamples) -> NumpySamples:
        return samples[np.newaxis, :]

    @override
    @staticmethod
    def _remove_channel_axis(samples: NumpySamples) -> NumpySamples:
        mono: NumpySamples = samples[0]
        return mono

    @override
    @staticmethod
    def _concatenate(samples_list: list[NumpySamples]) -> NumpySamples:
        return np.concatenate(samples_list, axis=1)

    @override
    def _is_finite(self) -> bool:
        return bool(np.isfinite(self.samples).all())

    @override
    def _peak_amplitude(self) -> float:
        if self.samples.size == 0:
            return 0.0
        return float(np.abs(self.samples).max())

    @override
    def _cast(self, sample_format: SampleFormat) -> NumpySamples:
        return self.samples.astype(sample_format.numpy_dtype)

    @override
    def _dequantize(self, sample_format: SampleFormat, full_scale: int) -> NumpySamples:
        return self.samples.astype(sample_format.numpy_dtype) / full_scale

    @override
    def _quantize(self, sample_format: SampleFormat, full_scale: int) -> NumpySamples:
        # Clipping before scaling keeps every value within int64.
        clipped: NumpySamples = np.clip(self.samples, -1.0, 1.0)
        scaled: NDArray[np.int64] = np.rint(clipped * full_scale).astype(np.int64)
        return self._saturate(np.clip(scaled, -full_scale, full_scale), sample_format)

    @override
    def _requantize(
        self, sample_format: SampleFormat, multiplier: int, divisor: int
    ) -> NumpySamples:
        scaled: NDArray[np.int64] = self._divide_rounding_half_to_even(
            self.samples.astype(np.int64) * multiplier, divisor
        )
        return self._saturate(scaled, sample_format)

    @staticmethod
    def _saturate(samples: NDArray[np.int64], sample_format: SampleFormat) -> NumpySamples:
        saturated: NDArray[np.int64] = np.clip(
            samples, sample_format.integer_minimum, sample_format.integer_maximum
        )
        return saturated.astype(sample_format.numpy_dtype)

    @staticmethod
    def _divide_rounding_half_to_even(
        dividend: NDArray[np.int64], divisor: int
    ) -> NDArray[np.int64]:
        quotient: NDArray[np.int64] = dividend // divisor
        doubled_remainder: NDArray[np.int64] = 2 * (dividend - quotient * divisor)
        is_rounded_up: NDArray[np.bool] = (doubled_remainder > divisor) | (
            (doubled_remainder == divisor) & (quotient % 2 == 1)
        )
        return quotient + is_rounded_up

    @override
    def _slice(self, start_sample: int, stop_sample: int) -> NumpySamples:
        return self.samples[:, start_sample:stop_sample]

    @override
    def _pad(
        self,
        leading_sample_count: int,
        trailing_sample_count: int,
        mode: PaddingMode,
        constant_value: float,
    ) -> NumpySamples:
        widths: tuple[tuple[int, int], tuple[int, int]] = (
            (0, 0),
            (leading_sample_count, trailing_sample_count),
        )
        if mode is PaddingMode.CONSTANT:
            return np.pad(self.samples, widths, constant_values=constant_value)
        return np.pad(self.samples, widths, mode=mode.value)

    @override
    def _mix_channels(self, weights: list[float]) -> NumpySamples:
        gains: NumpySamples = np.asarray(weights, dtype=self.samples.dtype)[:, np.newaxis]
        mixed: NumpySamples = (self.samples * gains).sum(axis=0, keepdims=True)
        return mixed

    @override
    def _select_channels(self, channel_indices: list[int]) -> NumpySamples:
        return self.samples[channel_indices]

    @override
    def _repeat_channel(self, channel_count: int) -> NumpySamples:
        return np.repeat(self.samples, channel_count, axis=0)

    @override
    def _resample(self, up: int, down: int, resampler: PolyphaseResampler) -> NumpySamples:
        return resampler.resample(self.samples, up, down)
