from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self, override

from .errors import (
    AudioShapeError,
    ChannelCountError,
    ChannelIndexError,
    IncompatibleAudioError,
    NonFiniteSampleError,
    SampleOverflowError,
    SampleRangeError,
    UnsupportedSampleFormatError,
)
from .padding_mode import PaddingMode
from .resampling import PolyphaseResampler
from .sample_conversion import IntegerScaling, OutOfRangePolicy, SampleConversionOptions
from .sample_format import SampleFormat
from .sample_layout import SampleLayout
from .time_rounding import TimeRounding

if TYPE_CHECKING:
    import torch

    from .numpy.container import NumpyAudioContainer
    from .tensor.container import TensorAudioContainer


@dataclass(frozen=True, eq=False, repr=False)
class AudioContainer[SamplesT](ABC):
    """
    Waveform samples together with their sample rate.

    Samples are stored channel-first, shape ``(channels, samples)``, in one of
    the `SampleFormat` data types. Every operation returns a new container and
    leaves this one unchanged, but the result may share memory with it (for
    example a slice is a view), so do not modify `samples` in place.

    Containers compare and hash by identity, since comparing samples
    element-wise has no single truth value.

    Attributes
    ----------
    samples : SamplesT
        Samples of shape ``(channels, samples)`` with at least one channel.
    sample_rate : int
        Samples per second per channel.
    """

    samples: SamplesT
    sample_rate: int

    def __post_init__(self) -> None:
        """
        Validate the sample rate and the samples.

        Raises
        ------
        TypeError
            If `sample_rate` is not an `int`.
        ValueError
            If `sample_rate` is not positive.
        AudioShapeError
            If `samples` is not 2-D or has no channels.
        UnsupportedSampleFormatError
            If no `SampleFormat` has the data type of `samples`.
        """
        self._validate_sample_rate(self.sample_rate)
        dimension_count: int = self._dimension_count(self.samples)
        if dimension_count != 2:
            raise AudioShapeError(
                f"samples must be 2-D (channels, samples), got {dimension_count} dimensions"
            )
        if self.channel_count < 1:
            raise AudioShapeError("samples must have at least one channel")
        # Looking up the format validates the data type.
        _: SampleFormat = self.sample_format

    @classmethod
    def from_layout(cls, samples: SamplesT, sample_rate: int, layout: SampleLayout) -> Self:
        """
        Build a container from samples in any layout.

        Parameters
        ----------
        samples : SamplesT
            Samples arranged as `layout` describes.
        sample_rate : int
            Samples per second per channel.
        layout : SampleLayout
            Arrangement of `samples`.

        Returns
        -------
        Self
            Container holding the samples channel-first.

        Raises
        ------
        AudioShapeError
            If `samples` does not have the dimensions of `layout`, or has no
            channels.
        TypeError
            If `sample_rate` is not an `int`.
        ValueError
            If `sample_rate` is not positive.
        UnsupportedSampleFormatError
            If no `SampleFormat` has the data type of `samples`.
        """
        dimension_count: int = cls._dimension_count(samples)
        if dimension_count != layout.dimension_count:
            raise AudioShapeError(
                f"{layout.value} samples must have {layout.dimension_count} dimension(s), "
                + f"got {dimension_count}"
            )
        channel_first: SamplesT
        match layout:
            case SampleLayout.CHANNEL_FIRST:
                channel_first = samples
            case SampleLayout.CHANNEL_LAST:
                channel_first = cls._transpose(samples)
            case SampleLayout.MONO:
                channel_first = cls._insert_channel_axis(samples)
        return cls(samples=channel_first, sample_rate=sample_rate)

    @classmethod
    def concatenate(cls, containers: Sequence[Self]) -> Self:
        """
        Join containers end to end along time.

        Parameters
        ----------
        containers : Sequence[Self]
            Containers in playback order, sharing sample rate, channel count
            and sample format.

        Returns
        -------
        Self
            Container whose sample count is the sum of the inputs'.

        Raises
        ------
        ValueError
            If `containers` is empty.
        IncompatibleAudioError
            If a container is not an instance of this class, or the
            containers differ in sample rate, channel count or sample format,
            or tensors lie on different devices.
        """
        if len(containers) == 0:
            raise ValueError("containers must not be empty")
        for index, container in enumerate(containers):
            if not isinstance(container, cls):
                raise IncompatibleAudioError(
                    f"containers[{index}] is a {type(container).__name__}, "
                    + f"not a {cls.__name__}; convert it with to_numpy or to_tensor first"
                )
        first: Self = containers[0]
        for index, container in enumerate(containers[1:], start=1):
            for name, expected, actual in (
                ("sample_rate", first.sample_rate, container.sample_rate),
                ("channel_count", first.channel_count, container.channel_count),
                ("sample_format", first.sample_format, container.sample_format),
            ):
                if expected != actual:
                    raise IncompatibleAudioError(
                        f"containers[{index}] has {name} {actual}, but containers[0] has {expected}"
                    )
        return cls(
            samples=cls._concatenate([container.samples for container in containers]),
            sample_rate=first.sample_rate,
        )

    @property
    @abstractmethod
    def channel_count(self) -> int:
        """
        Return the number of channels.

        Returns
        -------
        int
            Size of the first dimension of `samples`.
        """

    @property
    @abstractmethod
    def sample_count(self) -> int:
        """
        Return the number of samples per channel.

        Returns
        -------
        int
            Size of the second dimension of `samples`.
        """

    @property
    @abstractmethod
    def sample_format(self) -> SampleFormat:
        """
        Return the format of the samples.

        Returns
        -------
        SampleFormat
            Format matching the data type of `samples`.

        Raises
        ------
        UnsupportedSampleFormatError
            If no format has the data type of `samples`.
        """

    @property
    def duration_seconds(self) -> float:
        """
        Return the length of the audio in seconds.

        Returns
        -------
        float
            `sample_count` divided by `sample_rate`.
        """
        return self.sample_count / self.sample_rate

    def to_layout(self, layout: SampleLayout) -> SamplesT:
        """
        Return the samples arranged in a layout.

        Parameters
        ----------
        layout : SampleLayout
            Arrangement of the returned samples.

        Returns
        -------
        SamplesT
            The samples, possibly as a view of `samples`.

        Raises
        ------
        ChannelCountError
            If `layout` is `SampleLayout.MONO` and the audio has more than one
            channel; downmix it with `downmix_to_mono` first.
        """
        if layout is SampleLayout.MONO and self.channel_count != 1:
            raise ChannelCountError(
                f"The mono layout needs 1 channel, got {self.channel_count}; "
                + "call downmix_to_mono or select_channels first"
            )
        match layout:
            case SampleLayout.CHANNEL_FIRST:
                return self.samples
            case SampleLayout.CHANNEL_LAST:
                return self._transpose(self.samples)
            case SampleLayout.MONO:
                return self._remove_channel_axis(self.samples)

    def to_sample_format(
        self,
        sample_format: SampleFormat,
        options: SampleConversionOptions = SampleConversionOptions(),
    ) -> Self:
        """
        Convert the samples to another format.

        With ``full_scale`` the integer `options.integer_scaling` assigns to
        an amplitude of 1:

        - Integer PCM to floating point divides by ``full_scale``.
        - Floating point to integer PCM clips to ``[-1, 1]`` (or raises, as
          `options.out_of_range` says), multiplies by ``full_scale``, rounds
          half to even and saturates at the integer range, so 1.0 becomes
          the largest integer under either scaling.
        - Between integer formats, samples are multiplied by the ratio of the
          two full scales, rounded half to even and saturated.
        - Between floating-point formats, values are only cast, without
          clipping.

        Under the default `IntegerScaling.POWER_OF_TWO`, integer samples
        survive a round trip through a floating-point format whose mantissa
        holds them (`INT16` through either, `INT32` through `FLOAT64`), and
        `INT16` survives one through `INT32`.

        Parameters
        ----------
        sample_format : SampleFormat
            Format of the returned samples.
        options : SampleConversionOptions, optional
            Integer scaling and out-of-range policy, by default powers of two
            and clipping.

        Returns
        -------
        Self
            Converted container, or this one if it already has the format.

        Raises
        ------
        NonFiniteSampleError
            If floating-point samples containing NaN or infinity are converted
            to integer PCM.
        SampleOverflowError
            If floating-point samples outside ``[-1, 1]`` are converted to
            integer PCM under `OutOfRangePolicy.RAISE`.
        """
        source_format: SampleFormat = self.sample_format
        if sample_format is source_format:
            return self
        if source_format.is_floating_point and not sample_format.is_floating_point:
            if not self._is_finite():
                raise NonFiniteSampleError(
                    "Samples containing NaN or infinity cannot be converted to "
                    + sample_format.value
                )
            if options.out_of_range is OutOfRangePolicy.RAISE:
                peak_amplitude: float = self._peak_amplitude()
                if peak_amplitude > 1.0:
                    raise SampleOverflowError(
                        f"Samples reach amplitude {peak_amplitude}, outside [-1, 1]"
                    )
        return replace(
            self, samples=self._converted_samples(sample_format, options.integer_scaling)
        )

    def slice_samples(self, start_sample: int, stop_sample: int) -> Self:
        """
        Return the samples in an index range.

        Parameters
        ----------
        start_sample : int
            Index of the first sample.
        stop_sample : int
            Exclusive index of the last sample.

        Returns
        -------
        Self
            Container with ``stop_sample - start_sample`` samples per channel.

        Raises
        ------
        SampleRangeError
            Unless ``0 <= start_sample <= stop_sample <= sample_count``.
        """
        if not 0 <= start_sample <= stop_sample <= self.sample_count:
            raise SampleRangeError(
                f"Sample range [{start_sample}, {stop_sample}) is not within "
                + f"[0, {self.sample_count}]"
            )
        return replace(self, samples=self._slice(start_sample, stop_sample))

    def slice_seconds(
        self,
        start_seconds: float,
        stop_seconds: float,
        rounding: TimeRounding = TimeRounding.NEAREST,
    ) -> Self:
        """
        Return the samples in a time range.

        Parameters
        ----------
        start_seconds : float
            Time of the first sample.
        stop_seconds : float
            Exclusive time of the last sample.
        rounding : TimeRounding, optional
            Conversion of both bounds to sample indices, by default the
            nearest index.

        Returns
        -------
        Self
            Container covering the time range.

        Raises
        ------
        ValueError
            If a bound is NaN or infinite.
        SampleRangeError
            If the range does not lie within ``[0, duration_seconds]`` or ends
            before it starts.
        """
        return self.slice_samples(
            rounding.sample_index(start_seconds, self.sample_rate),
            rounding.sample_index(stop_seconds, self.sample_rate),
        )

    def pad(
        self,
        leading_sample_count: int = 0,
        trailing_sample_count: int = 0,
        mode: PaddingMode = PaddingMode.CONSTANT,
        constant_value: float = 0.0,
    ) -> Self:
        """
        Add samples before and after the audio.

        Both containers pad identically in every mode, for every sample
        format and for padding longer than the audio.

        Parameters
        ----------
        leading_sample_count : int, optional
            Samples added before the audio, by default 0.
        trailing_sample_count : int, optional
            Samples added after the audio, by default 0.
        mode : PaddingMode, optional
            Values of the added samples, by default a constant.
        constant_value : float, optional
            Sample value under `PaddingMode.CONSTANT`, in the units of the
            sample format, by default 0 (silence).

        Returns
        -------
        Self
            Padded container, or this one if both counts are 0.

        Raises
        ------
        ValueError
            If a count is negative, a non-zero `constant_value` is given with
            another mode, `constant_value` is not representable in the sample
            format (NaN, infinite or beyond the range of floating-point
            samples, or not an integer within the range of integer samples),
            or audio without samples is padded in a mode other than
            `PaddingMode.CONSTANT`.
        """
        for name, count in (
            ("leading_sample_count", leading_sample_count),
            ("trailing_sample_count", trailing_sample_count),
        ):
            if count < 0:
                raise ValueError(f"{name} must be non-negative, got {count}")
        if mode is not PaddingMode.CONSTANT and constant_value != 0.0:
            raise ValueError(
                f"constant_value applies only to PaddingMode.CONSTANT, got {mode.name}"
            )
        sample_format: SampleFormat = self.sample_format
        if sample_format.is_floating_point:
            maximum: float = sample_format.floating_point_maximum
            # The comparison also rejects NaN.
            if not -maximum <= constant_value <= maximum:
                raise ValueError(
                    f"constant_value must be finite and within the {sample_format.value} "
                    + f"range, got {constant_value}"
                )
        elif not (
            constant_value.is_integer()
            and sample_format.integer_minimum <= constant_value <= sample_format.integer_maximum
        ):
            raise ValueError(
                f"constant_value must be an integer within the {sample_format.value} range, "
                + f"got {constant_value}"
            )
        if leading_sample_count == trailing_sample_count == 0:
            return self
        if mode is not PaddingMode.CONSTANT and self.sample_count == 0:
            raise ValueError(f"Audio without samples cannot be padded in {mode.name} mode")
        return replace(
            self,
            samples=self._pad(leading_sample_count, trailing_sample_count, mode, constant_value),
        )

    def downmix_to_mono(self, weights: Sequence[float] | None = None) -> Self:
        """
        Mix all channels into one.

        Parameters
        ----------
        weights : Sequence[float] | None, optional
            Gain of each channel in the weighted sum; ``None`` averages the
            channels with equal weights.

        Returns
        -------
        Self
            Single-channel container, or this one if it is mono and no
            weights are given.

        Raises
        ------
        UnsupportedSampleFormatError
            If the samples are integer PCM; convert them with
            `to_sample_format` first.
        ChannelCountError
            If the number of weights differs from the channel count.
        ValueError
            If a weight is not finite.
        """
        self._require_floating_point("downmix_to_mono")
        channel_weights: list[float]
        if weights is None:
            if self.channel_count == 1:
                return self
            channel_weights = [1.0 / self.channel_count] * self.channel_count
        else:
            if len(weights) != self.channel_count:
                raise ChannelCountError(
                    f"Got {len(weights)} weights for {self.channel_count} channels"
                )
            if not all(math.isfinite(weight) for weight in weights):
                raise ValueError(f"weights must be finite, got {list(weights)}")
            channel_weights = list(weights)
        return replace(self, samples=self._mix_channels(channel_weights))

    def select_channels(self, channel_indices: Sequence[int]) -> Self:
        """
        Return chosen channels in a chosen order.

        Parameters
        ----------
        channel_indices : Sequence[int]
            Indices of the channels to keep, in output order. An index may
            repeat, for example ``[1, 0]`` swaps a stereo pair.

        Returns
        -------
        Self
            Container with ``len(channel_indices)`` channels.

        Raises
        ------
        ValueError
            If `channel_indices` is empty.
        ChannelIndexError
            If an index is not within ``[0, channel_count)``.
        """
        if len(channel_indices) == 0:
            raise ValueError("channel_indices must not be empty")
        invalid_indices: list[int] = [
            index for index in channel_indices if not 0 <= index < self.channel_count
        ]
        if invalid_indices:
            raise ChannelIndexError(
                f"Channel indices {invalid_indices} are not within [0, {self.channel_count})"
            )
        return replace(self, samples=self._select_channels(list(channel_indices)))

    def upmix_from_mono(self, channel_count: int) -> Self:
        """
        Copy a single channel into several identical channels.

        Parameters
        ----------
        channel_count : int
            Number of output channels.

        Returns
        -------
        Self
            Container with `channel_count` copies of the channel.

        Raises
        ------
        ValueError
            If `channel_count` is not positive.
        ChannelCountError
            If the audio is not mono.
        """
        if channel_count < 1:
            raise ValueError(f"channel_count must be at least 1, got {channel_count}")
        if self.channel_count != 1:
            raise ChannelCountError(f"upmix_from_mono needs 1 channel, got {self.channel_count}")
        if channel_count == 1:
            return self
        return replace(self, samples=self._repeat_channel(channel_count))

    def resample(
        self, sample_rate: int, resampler: PolyphaseResampler = PolyphaseResampler()
    ) -> Self:
        """
        Convert the samples to another sample rate.

        The ratio of the two rates is reduced to lowest terms and passed to
        `resampler`. The result has
        ``ceil(sample_count * sample_rate / self.sample_rate)`` samples and
        the same sample format.

        Parameters
        ----------
        sample_rate : int
            Sample rate of the returned container.
        resampler : PolyphaseResampler, optional
            Filter window and boundary handling, by default SciPy's Kaiser
            window with beta 5 and silence beyond both ends.

        Returns
        -------
        Self
            Resampled container, or this one if the rate is unchanged.

        Raises
        ------
        TypeError
            If `sample_rate` is not an `int`.
        ValueError
            If `sample_rate` is not positive.
        UnsupportedSampleFormatError
            If the samples are integer PCM; convert them with
            `to_sample_format` first.
        """
        self._validate_sample_rate(sample_rate)
        self._require_floating_point("resample")
        if sample_rate == self.sample_rate:
            return self
        divisor: int = math.gcd(sample_rate, self.sample_rate)
        return replace(
            self,
            samples=self._resample(sample_rate // divisor, self.sample_rate // divisor, resampler),
            sample_rate=sample_rate,
        )

    @abstractmethod
    def to_numpy(self) -> NumpyAudioContainer:
        """
        Return the audio as a NumPy container.

        Returns
        -------
        NumpyAudioContainer
            Container with the same samples in a NumPy array on the CPU.
        """

    @abstractmethod
    def to_tensor(self, device: torch.device | None = None) -> TensorAudioContainer:
        """
        Return the audio as a torch container.

        Parameters
        ----------
        device : torch.device | None, optional
            Device of the returned tensor; ``None`` keeps the device of tensor
            samples and places NumPy samples on the CPU.

        Returns
        -------
        TensorAudioContainer
            Container with the same samples in a tensor.

        Raises
        ------
        ModuleNotFoundError
            If torch is not installed.
        """

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(channel_count={self.channel_count}, "
            + f"sample_count={self.sample_count}, sample_rate={self.sample_rate}, "
            + f"sample_format={self.sample_format.value})"
        )

    def _converted_samples(
        self, sample_format: SampleFormat, integer_scaling: IntegerScaling
    ) -> SamplesT:
        source_format: SampleFormat = self.sample_format
        if source_format.is_floating_point and sample_format.is_floating_point:
            return self._cast(sample_format)
        source_full_scale: int = integer_scaling.full_scale(source_format)
        target_full_scale: int = integer_scaling.full_scale(sample_format)
        if sample_format.is_floating_point:
            return self._dequantize(sample_format, source_full_scale)
        if source_format.is_floating_point:
            return self._quantize(sample_format, target_full_scale)
        divisor: int = math.gcd(target_full_scale, source_full_scale)
        return self._requantize(
            sample_format, target_full_scale // divisor, source_full_scale // divisor
        )

    @staticmethod
    def _validate_sample_rate(sample_rate: int) -> None:
        # The exact type check also rejects bool, and a float rate would only fail later in
        # math.gcd.
        if type(sample_rate) is not int:
            raise TypeError(f"sample_rate must be an int, got {type(sample_rate).__name__}")
        if sample_rate < 1:
            raise ValueError(f"sample_rate must be at least 1, got {sample_rate}")

    def _require_floating_point(self, operation_name: str) -> None:
        if not self.sample_format.is_floating_point:
            raise UnsupportedSampleFormatError(
                f"{operation_name} needs floating-point samples, got "
                + f"{self.sample_format.value}; call to_sample_format first"
            )

    @staticmethod
    @abstractmethod
    def _dimension_count(samples: SamplesT) -> int: ...

    @staticmethod
    @abstractmethod
    def _transpose(samples: SamplesT) -> SamplesT: ...

    @staticmethod
    @abstractmethod
    def _insert_channel_axis(samples: SamplesT) -> SamplesT: ...

    @staticmethod
    @abstractmethod
    def _remove_channel_axis(samples: SamplesT) -> SamplesT: ...

    @staticmethod
    @abstractmethod
    def _concatenate(samples_list: list[SamplesT]) -> SamplesT:
        """
        Join samples of matching format and channel count along time.

        Raises
        ------
        IncompatibleAudioError
            If the samples cannot be joined for a backend-specific reason.
        """

    @abstractmethod
    def _is_finite(self) -> bool: ...

    @abstractmethod
    def _peak_amplitude(self) -> float: ...

    @abstractmethod
    def _cast(self, sample_format: SampleFormat) -> SamplesT:
        """Cast floating-point samples to another floating-point format, without scaling."""

    @abstractmethod
    def _dequantize(self, sample_format: SampleFormat, full_scale: int) -> SamplesT:
        """Cast integer samples to a floating-point format and divide them by `full_scale`."""

    @abstractmethod
    def _quantize(self, sample_format: SampleFormat, full_scale: int) -> SamplesT:
        """
        Convert finite floating-point samples to an integer format.

        Clips to ``[-1, 1]``, multiplies by `full_scale`, rounds half to even,
        clips to ``[-full_scale, full_scale]`` (which the scaled value may pass
        when the floating-point type cannot represent `full_scale`) and
        saturates at the integer range.
        """

    @abstractmethod
    def _requantize(self, sample_format: SampleFormat, multiplier: int, divisor: int) -> SamplesT:
        """
        Convert integer samples to another integer format.

        Multiplies by ``multiplier / divisor`` in exact integer arithmetic,
        rounds half to even and saturates at the integer range.
        """

    @abstractmethod
    def _slice(self, start_sample: int, stop_sample: int) -> SamplesT: ...

    @abstractmethod
    def _pad(
        self,
        leading_sample_count: int,
        trailing_sample_count: int,
        mode: PaddingMode,
        constant_value: float,
    ) -> SamplesT: ...

    @abstractmethod
    def _mix_channels(self, weights: list[float]) -> SamplesT: ...

    @abstractmethod
    def _select_channels(self, channel_indices: list[int]) -> SamplesT: ...

    @abstractmethod
    def _repeat_channel(self, channel_count: int) -> SamplesT: ...

    @abstractmethod
    def _resample(self, up: int, down: int, resampler: PolyphaseResampler) -> SamplesT: ...
