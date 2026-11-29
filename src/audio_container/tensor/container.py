from __future__ import annotations

from typing import Self, override

import numpy as np
import torch
from numpy.typing import NDArray

from ..container import AudioContainer
from ..errors import IncompatibleAudioError, UnsupportedSampleFormatError
from ..numpy.container import NumpyAudioContainer
from ..padding_mode import PaddingMode
from ..resampling import PolyphaseResampler
from ..sample_format import SampleFormat
from ..types import NumpySamples, TensorSamples

_TORCH_DTYPES: dict[SampleFormat, torch.dtype] = {
    SampleFormat.FLOAT32: torch.float32,
    SampleFormat.FLOAT64: torch.float64,
    SampleFormat.INT16: torch.int16,
    SampleFormat.INT32: torch.int32,
}
_SAMPLE_FORMATS: dict[torch.dtype, SampleFormat] = {
    dtype: sample_format for sample_format, dtype in _TORCH_DTYPES.items()
}


class TensorAudioContainer(AudioContainer[TensorSamples]):
    """
    Audio held in a torch tensor of shape ``(channels, samples)``.

    The tensor stays on its device through every operation except
    `resample`, which filters on the CPU and moves the result back, detached
    from autograd. `pad` matches `NumpyAudioContainer` in every
    `PaddingMode`: torch itself lacks the symmetric mode and limits reflect
    and wrap padding in length and data type, so those modes gather samples
    by index instead.

    Attributes
    ----------
    samples : TensorSamples
        Samples of shape ``(channels, samples)`` in a `SampleFormat` data type.
    sample_rate : int
        Samples per second per channel.
    """

    @classmethod
    def from_numpy(cls, container: NumpyAudioContainer, device: torch.device | None = None) -> Self:
        """
        Build a torch container from a NumPy container.

        The tensor is a copy in native byte order, so it never shares memory
        with the array, and arrays with negative strides or big-endian data
        convert too.

        Parameters
        ----------
        container : NumpyAudioContainer
            Audio to convert.
        device : torch.device | None, optional
            Device of the tensor; ``None`` places it on the CPU.

        Returns
        -------
        Self
            Container with the same samples, format and sample rate.
        """
        # torch rejects arrays with negative strides or non-native byte order.
        native_samples: NumpySamples = np.ascontiguousarray(
            container.samples, dtype=container.sample_format.numpy_dtype
        )
        return cls(
            samples=torch.tensor(native_samples, device=device),
            sample_rate=container.sample_rate,
        )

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
        sample_format: SampleFormat | None = _SAMPLE_FORMATS.get(self.samples.dtype)
        if sample_format is None:
            raise UnsupportedSampleFormatError(
                f"Unsupported sample data type {self.samples.dtype}; "
                + f"expected one of {', '.join(str(dtype) for dtype in _SAMPLE_FORMATS)}"
            )
        return sample_format

    @override
    def to_numpy(self) -> NumpyAudioContainer:
        """
        Return the audio as a NumPy container.

        The array is a copy detached from autograd, so it never shares memory
        with `samples`.

        Returns
        -------
        NumpyAudioContainer
            Container with the same samples, format and sample rate.
        """
        return NumpyAudioContainer(
            samples=self.samples.detach().to("cpu", copy=True).numpy(),
            sample_rate=self.sample_rate,
        )

    @override
    def to_tensor(self, device: torch.device | None = None) -> TensorAudioContainer:
        """
        Return the audio on a device.

        Parameters
        ----------
        device : torch.device | None, optional
            Device of the returned tensor; ``None`` keeps the current one.

        Returns
        -------
        TensorAudioContainer
            This container if the samples are already on `device`, otherwise
            a copy on `device`.
        """
        if device is None:
            return self
        # `Tensor.to` returns the tensor itself when it is already on the device, which also
        # resolves aliases such as "cuda" for "cuda:0".
        moved: TensorSamples = self.samples.to(device)
        if moved is self.samples:
            return self
        return TensorAudioContainer(samples=moved, sample_rate=self.sample_rate)

    @override
    @staticmethod
    def _dimension_count(samples: TensorSamples) -> int:
        return samples.ndim

    @override
    @staticmethod
    def _transpose(samples: TensorSamples) -> TensorSamples:
        return samples.transpose(0, 1)

    @override
    @staticmethod
    def _insert_channel_axis(samples: TensorSamples) -> TensorSamples:
        return samples.unsqueeze(0)

    @override
    @staticmethod
    def _remove_channel_axis(samples: TensorSamples) -> TensorSamples:
        return samples[0]

    @override
    @staticmethod
    def _concatenate(samples_list: list[TensorSamples]) -> TensorSamples:
        device: torch.device = samples_list[0].device
        for index, samples in enumerate(samples_list[1:], start=1):
            if samples.device != device:
                raise IncompatibleAudioError(
                    f"containers[{index}] is on {samples.device}, but containers[0] is on {device}"
                )
        return torch.cat(samples_list, dim=1)

    @override
    def _is_finite(self) -> bool:
        return bool(torch.isfinite(self.samples).all())

    @override
    def _peak_amplitude(self) -> float:
        if self.samples.numel() == 0:
            return 0.0
        return float(self.samples.abs().max())

    @override
    def _cast(self, sample_format: SampleFormat) -> TensorSamples:
        return self.samples.to(_TORCH_DTYPES[sample_format])

    @override
    def _dequantize(self, sample_format: SampleFormat, full_scale: int) -> TensorSamples:
        return self.samples.to(_TORCH_DTYPES[sample_format]) / full_scale

    @override
    def _quantize(self, sample_format: SampleFormat, full_scale: int) -> TensorSamples:
        # Clipping before scaling keeps every value within int64.
        clipped: TensorSamples = self.samples.clamp(-1.0, 1.0)
        scaled: torch.Tensor = torch.round(clipped * full_scale).to(torch.int64)
        return self._saturate(scaled.clamp(-full_scale, full_scale), sample_format)

    @override
    def _requantize(
        self, sample_format: SampleFormat, multiplier: int, divisor: int
    ) -> TensorSamples:
        scaled: torch.Tensor = self._divide_rounding_half_to_even(
            self.samples.to(torch.int64) * multiplier, divisor
        )
        return self._saturate(scaled, sample_format)

    @staticmethod
    def _saturate(samples: torch.Tensor, sample_format: SampleFormat) -> TensorSamples:
        saturated: torch.Tensor = samples.clamp(
            sample_format.integer_minimum, sample_format.integer_maximum
        )
        return saturated.to(_TORCH_DTYPES[sample_format])

    @staticmethod
    def _divide_rounding_half_to_even(dividend: torch.Tensor, divisor: int) -> torch.Tensor:
        quotient: torch.Tensor = torch.div(dividend, divisor, rounding_mode="floor")
        doubled_remainder: torch.Tensor = 2 * (dividend - quotient * divisor)
        is_rounded_up: torch.Tensor = (doubled_remainder > divisor) | (
            (doubled_remainder == divisor) & (quotient % 2 == 1)
        )
        return quotient + is_rounded_up.to(torch.int64)

    @override
    def _slice(self, start_sample: int, stop_sample: int) -> TensorSamples:
        return self.samples[:, start_sample:stop_sample]

    @override
    def _pad(
        self,
        leading_sample_count: int,
        trailing_sample_count: int,
        mode: PaddingMode,
        constant_value: float,
    ) -> TensorSamples:
        if mode is PaddingMode.CONSTANT:
            return torch.nn.functional.pad(
                self.samples, (leading_sample_count, trailing_sample_count), value=constant_value
            )
        # torch has no symmetric mode, and its reflect and circular modes reject padding longer
        # than the audio and integer tensors. Gathering the sample indices NumPy pads with gives
        # every mode, length and data type exactly NumPy's result.
        indices: NDArray[np.intp] = np.pad(
            np.arange(self.sample_count),
            (leading_sample_count, trailing_sample_count),
            mode=mode.value,
        )
        index: torch.Tensor = torch.as_tensor(
            indices, dtype=torch.int64, device=self.samples.device
        )
        return self.samples.index_select(1, index)

    @override
    def _mix_channels(self, weights: list[float]) -> TensorSamples:
        gains: torch.Tensor = torch.tensor(
            weights, dtype=self.samples.dtype, device=self.samples.device
        )
        return (self.samples * gains.unsqueeze(1)).sum(dim=0, keepdim=True)

    @override
    def _select_channels(self, channel_indices: list[int]) -> TensorSamples:
        index: torch.Tensor = torch.tensor(
            channel_indices, dtype=torch.int64, device=self.samples.device
        )
        return self.samples.index_select(0, index)

    @override
    def _repeat_channel(self, channel_count: int) -> TensorSamples:
        return self.samples.repeat(channel_count, 1)

    @override
    def _resample(self, up: int, down: int, resampler: PolyphaseResampler) -> TensorSamples:
        resampled: NumpySamples = resampler.resample(self.samples.detach().cpu().numpy(), up, down)
        return torch.as_tensor(resampled, dtype=self.samples.dtype, device=self.samples.device)
