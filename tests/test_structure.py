from typing import cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from audio_container import (
    ChannelCountError,
    ChannelIndexError,
    IncompatibleAudioError,
    NumpyAudioContainer,
    SampleFormat,
    SampleRangeError,
    TensorAudioContainer,
    TimeRounding,
    UnsupportedSampleFormatError,
)

from .conftest import Backend, Container, build, samples_of, stereo_ramp


class TestSlicing:
    def test_slice_samples(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = stereo_ramp(100)
        sliced: Container = build(samples, 8000, backend).slice_samples(10, 30)
        np.testing.assert_array_equal(samples_of(sliced), samples[:, 10:30])
        assert sliced.sample_rate == 8000

    def test_empty_slice(self, backend: Backend) -> None:
        assert build(stereo_ramp(100), 8000, backend).slice_samples(5, 5).sample_count == 0

    @pytest.mark.parametrize(("start", "stop"), [(-1, 10), (10, 5), (0, 101), (101, 101)])
    def test_slice_out_of_range(self, backend: Backend, start: int, stop: int) -> None:
        with pytest.raises(SampleRangeError):
            build(stereo_ramp(100), 8000, backend).slice_samples(start, stop)

    def test_slice_seconds(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = stereo_ramp(8000)
        sliced: Container = build(samples, 8000, backend).slice_seconds(0.25, 0.5)
        np.testing.assert_array_equal(samples_of(sliced), samples[:, 2000:4000])

    def test_slice_seconds_rounds_to_nearest_sample(self, backend: Backend) -> None:
        sliced: Container = build(stereo_ramp(8000), 8000, backend).slice_seconds(0.10004, 0.19996)
        assert sliced.sample_count == 800

    @pytest.mark.parametrize(
        ("rounding", "start_sample", "stop_sample"),
        [
            (TimeRounding.NEAREST, 801, 1601),
            (TimeRounding.FLOOR, 800, 1600),
            (TimeRounding.CEIL, 801, 1601),
        ],
    )
    def test_slice_seconds_rounding(
        self, backend: Backend, rounding: TimeRounding, start_sample: int, stop_sample: int
    ) -> None:
        samples: NDArray[np.float32] = stereo_ramp(8000)
        sliced: Container = build(samples, 8000, backend).slice_seconds(0.1001, 0.2001, rounding)
        np.testing.assert_array_equal(samples_of(sliced), samples[:, start_sample:stop_sample])

    def test_slice_seconds_to_end(self, backend: Backend) -> None:
        container: Container = build(stereo_ramp(1001), 8000, backend)
        assert container.slice_seconds(0.0, container.duration_seconds).sample_count == 1001

    @pytest.mark.parametrize(("start", "stop"), [(-0.1, 0.5), (0.5, 0.25), (0.0, 1.1)])
    def test_slice_seconds_out_of_range(self, backend: Backend, start: float, stop: float) -> None:
        with pytest.raises(SampleRangeError):
            build(stereo_ramp(8000), 8000, backend).slice_seconds(start, stop)

    @pytest.mark.parametrize("bound", [float("nan"), float("inf")])
    def test_slice_seconds_non_finite(self, backend: Backend, bound: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            build(stereo_ramp(8000), 8000, backend).slice_seconds(0.0, bound)


class TestConcatenation:
    def test_concatenate(self) -> None:
        samples: NDArray[np.float32] = stereo_ramp(30)
        parts: list[NumpyAudioContainer] = [
            NumpyAudioContainer(samples=samples[:, start : start + 10], sample_rate=8000)
            for start in (0, 10, 20)
        ]
        for joined in (
            NumpyAudioContainer.concatenate(parts),
            TensorAudioContainer.concatenate([part.to_tensor() for part in parts]),
        ):
            np.testing.assert_array_equal(samples_of(joined), samples)
            assert joined.sample_rate == 8000

    def test_concatenate_one(self) -> None:
        container: NumpyAudioContainer = NumpyAudioContainer(
            samples=stereo_ramp(10), sample_rate=8000
        )
        joined: NumpyAudioContainer = NumpyAudioContainer.concatenate([container])
        np.testing.assert_array_equal(joined.samples, container.samples)

    def test_concatenate_nothing(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            NumpyAudioContainer.concatenate([])

    @pytest.mark.parametrize(
        "other",
        [
            NumpyAudioContainer(samples=stereo_ramp(10), sample_rate=16000),
            NumpyAudioContainer(samples=stereo_ramp(10)[:1], sample_rate=8000),
            NumpyAudioContainer(samples=stereo_ramp(10).astype(np.float64), sample_rate=8000),
        ],
        ids=["sample_rate", "channel_count", "sample_format"],
    )
    def test_concatenate_incompatible(self, other: NumpyAudioContainer) -> None:
        container: NumpyAudioContainer = NumpyAudioContainer(
            samples=stereo_ramp(10), sample_rate=8000
        )
        with pytest.raises(IncompatibleAudioError):
            NumpyAudioContainer.concatenate([container, other])
        with pytest.raises(IncompatibleAudioError):
            TensorAudioContainer.concatenate([container.to_tensor(), other.to_tensor()])

    def test_concatenate_mixed_containers(self) -> None:
        container: NumpyAudioContainer = NumpyAudioContainer(
            samples=stereo_ramp(10), sample_rate=8000
        )
        tensor: TensorAudioContainer = container.to_tensor()
        mixed: list[NumpyAudioContainer | TensorAudioContainer] = [container, tensor]
        # Untyped callers can mix containers, which the runtime check rejects.
        with pytest.raises(IncompatibleAudioError, match=r"containers\[1\] is a TensorAudio"):
            NumpyAudioContainer.concatenate(cast("list[NumpyAudioContainer]", mixed))
        with pytest.raises(IncompatibleAudioError, match=r"containers\[0\] is a NumpyAudio"):
            TensorAudioContainer.concatenate(cast("list[TensorAudioContainer]", mixed))

    def test_concatenate_across_devices(self) -> None:
        container: TensorAudioContainer = TensorAudioContainer(
            samples=torch.zeros((1, 4)), sample_rate=8000
        )
        elsewhere: TensorAudioContainer = TensorAudioContainer(
            samples=torch.zeros((1, 4), device="meta"), sample_rate=8000
        )
        with pytest.raises(IncompatibleAudioError, match="meta"):
            TensorAudioContainer.concatenate([container, elsewhere])


class TestChannels:
    def test_downmix_averages(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.array([[1.0, 0.5, -1.0], [0.0, 0.5, 1.0]], np.float32)
        mono: Container = build(samples, 8000, backend).downmix_to_mono()
        np.testing.assert_array_equal(samples_of(mono), [[0.5, 0.5, 0.0]])
        assert mono.sample_format is SampleFormat.FLOAT32

    def test_downmix_with_weights(self, backend: Backend) -> None:
        samples: NDArray[np.float64] = np.array([[1.0, 0.5], [0.0, 0.5], [0.5, -1.0]], np.float64)
        mono: Container = build(samples, 8000, backend).downmix_to_mono([0.5, 0.25, 1.0])
        np.testing.assert_allclose(samples_of(mono), [[1.0, -0.625]])

    def test_downmix_mono_with_weight_scales(self, backend: Backend) -> None:
        mono: Container = build(np.array([[0.5, -0.5]], np.float32), 8000, backend).downmix_to_mono(
            [2.0]
        )
        np.testing.assert_array_equal(samples_of(mono), [[1.0, -1.0]])

    def test_downmix_weight_count(self, backend: Backend) -> None:
        with pytest.raises(ChannelCountError):
            build(stereo_ramp(4), 8000, backend).downmix_to_mono([1.0])

    def test_downmix_weights_must_be_finite(self, backend: Backend) -> None:
        with pytest.raises(ValueError, match="finite"):
            build(stereo_ramp(4), 8000, backend).downmix_to_mono([1.0, float("nan")])

    def test_downmix_of_mono_returns_self(self, backend: Backend) -> None:
        container: Container = build(stereo_ramp(10)[:1], 8000, backend)
        assert container.downmix_to_mono() is container

    def test_downmix_rejects_integers(self, backend: Backend) -> None:
        with pytest.raises(UnsupportedSampleFormatError):
            build(np.zeros((2, 4), np.int16), 8000, backend).downmix_to_mono()

    def test_select_channels_reorders_and_repeats(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.stack(
            [np.full(4, value, np.float32) for value in (0.0, 0.1, 0.2)]
        )
        selected: Container = build(samples, 8000, backend).select_channels([2, 0, 2])
        np.testing.assert_array_equal(samples_of(selected), samples[[2, 0, 2]])

    def test_select_channels_from_array(self, backend: Backend) -> None:
        indices: NDArray[np.int64] = np.array([1, 0])
        # NumPy index arrays work at runtime although they are not a `Sequence` statically.
        selected: Container = build(stereo_ramp(4), 8000, backend).select_channels(
            cast("list[int]", indices)
        )
        np.testing.assert_array_equal(samples_of(selected), stereo_ramp(4)[[1, 0]])

    @pytest.mark.parametrize("indices", [[2], [-1], [0, 5]])
    def test_select_channels_out_of_range(self, backend: Backend, indices: list[int]) -> None:
        with pytest.raises(ChannelIndexError):
            build(stereo_ramp(4), 8000, backend).select_channels(indices)

    def test_select_no_channels(self, backend: Backend) -> None:
        with pytest.raises(ValueError, match="empty"):
            build(stereo_ramp(4), 8000, backend).select_channels([])

    def test_upmix(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = stereo_ramp(10)[:1]
        upmixed: Container = build(samples, 8000, backend).upmix_from_mono(3)
        np.testing.assert_array_equal(samples_of(upmixed), np.repeat(samples, 3, axis=0))

    def test_upmix_works_on_integers(self, backend: Backend) -> None:
        upmixed: Container = build(np.array([[1, 2]], np.int16), 8000, backend).upmix_from_mono(2)
        np.testing.assert_array_equal(samples_of(upmixed), [[1, 2], [1, 2]])

    def test_upmix_needs_mono(self, backend: Backend) -> None:
        with pytest.raises(ChannelCountError):
            build(stereo_ramp(4), 8000, backend).upmix_from_mono(4)

    def test_upmix_to_no_channels(self, backend: Backend) -> None:
        with pytest.raises(ValueError, match="channel_count"):
            build(stereo_ramp(4)[:1], 8000, backend).upmix_from_mono(0)
