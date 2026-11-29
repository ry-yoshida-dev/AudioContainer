from typing import cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from audio_container import (
    AudioShapeError,
    ChannelCountError,
    NumpyAudioContainer,
    NumpySamples,
    SampleFormat,
    SampleLayout,
    TensorAudioContainer,
    UnsupportedSampleFormatError,
    UnsupportedSampleTypeError,
)

from .conftest import Backend, Container, build, samples_of, stereo_ramp


class TestValidation:
    @pytest.mark.parametrize("sample_rate", [0, -1])
    def test_non_positive_sample_rate(self, backend: Backend, sample_rate: int) -> None:
        with pytest.raises(ValueError, match="sample_rate"):
            build(stereo_ramp(4), sample_rate, backend)

    @pytest.mark.parametrize("sample_rate", [44100.0, True])
    def test_non_int_sample_rate(self, backend: Backend, sample_rate: float) -> None:
        with pytest.raises(TypeError, match="sample_rate must be an int"):
            # Untyped callers can pass any rate, which the runtime check rejects.
            build(stereo_ramp(4), cast("int", sample_rate), backend)

    def test_numpy_array_subclass(self) -> None:
        masked: NDArray[np.float32] = np.ma.masked_array(np.zeros((1, 4), np.float32))
        with pytest.raises(UnsupportedSampleTypeError, match="np.asarray"):
            NumpyAudioContainer(samples=masked, sample_rate=8000)

    def test_non_native_byte_order(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = stereo_ramp(4).astype(np.dtype(np.float32).newbyteorder("S"))
        container: Container = build(samples, 8000, backend)
        assert container.sample_format is SampleFormat.FLOAT32
        np.testing.assert_array_equal(samples_of(container), samples)

    @pytest.mark.parametrize("shape", [(4,), (1, 2, 4)])
    def test_numpy_dimensions(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(AudioShapeError):
            NumpyAudioContainer(samples=np.zeros(shape, np.float32), sample_rate=8000)

    @pytest.mark.parametrize("shape", [(4,), (1, 2, 4)])
    def test_tensor_dimensions(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(AudioShapeError):
            TensorAudioContainer(samples=torch.zeros(shape), sample_rate=8000)

    def test_numpy_without_channels(self) -> None:
        with pytest.raises(AudioShapeError):
            NumpyAudioContainer(samples=np.zeros((0, 4), np.float32), sample_rate=8000)

    def test_tensor_without_channels(self) -> None:
        with pytest.raises(AudioShapeError):
            TensorAudioContainer(samples=torch.zeros((0, 4)), sample_rate=8000)

    def test_numpy_dtype(self) -> None:
        with pytest.raises(UnsupportedSampleFormatError):
            # Untyped callers can pass any data type, which the runtime check rejects.
            samples: NumpySamples = cast("NumpySamples", np.zeros((1, 4), np.uint8))
            NumpyAudioContainer(samples=samples, sample_rate=8000)

    @pytest.mark.parametrize("dtype", [torch.uint8, torch.int64, torch.float16, torch.complex64])
    def test_tensor_dtype(self, dtype: torch.dtype) -> None:
        with pytest.raises(UnsupportedSampleFormatError):
            TensorAudioContainer(samples=torch.zeros((1, 4), dtype=dtype), sample_rate=8000)

    def test_empty_audio_is_allowed(self, backend: Backend) -> None:
        container: Container = build(np.zeros((2, 0), np.float32), 8000, backend)
        assert container.sample_count == 0
        assert container.duration_seconds == 0.0


class TestProperties:
    def test_shape_and_duration(self, backend: Backend) -> None:
        container: Container = build(stereo_ramp(16000), 8000, backend)
        assert container.channel_count == 2
        assert container.sample_count == 16000
        assert container.duration_seconds == 2.0
        assert container.sample_format is SampleFormat.FLOAT32

    def test_repr_summarizes(self, backend: Backend) -> None:
        container: Container = build(stereo_ramp(10), 8000, backend)
        assert repr(container) == (
            f"{type(container).__name__}(channel_count=2, sample_count=10, "
            + "sample_rate=8000, sample_format=float32)"
        )

    def test_identity_equality(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = stereo_ramp(10)
        first: Container = build(samples, 8000, backend)
        second: Container = build(samples, 8000, backend)
        assert first == first
        assert first != second
        assert len({first, second}) == 2


class TestLayout:
    def test_channel_last_round_trip(self) -> None:
        channel_last: NDArray[np.float32] = stereo_ramp(10).T.copy()
        container: NumpyAudioContainer = NumpyAudioContainer.from_layout(
            channel_last, 8000, SampleLayout.CHANNEL_LAST
        )
        assert container.channel_count == 2
        np.testing.assert_array_equal(container.samples, channel_last.T)
        np.testing.assert_array_equal(container.to_layout(SampleLayout.CHANNEL_LAST), channel_last)

    def test_tensor_channel_last_round_trip(self) -> None:
        channel_last: torch.Tensor = torch.tensor(stereo_ramp(10).T)
        container: TensorAudioContainer = TensorAudioContainer.from_layout(
            channel_last, 8000, SampleLayout.CHANNEL_LAST
        )
        assert container.channel_count == 2
        torch.testing.assert_close(container.to_layout(SampleLayout.CHANNEL_LAST), channel_last)

    def test_mono_round_trip(self) -> None:
        mono: NDArray[np.float32] = np.linspace(-1, 1, 10, dtype=np.float32)
        container: NumpyAudioContainer = NumpyAudioContainer.from_layout(
            mono, 8000, SampleLayout.MONO
        )
        assert container.samples.shape == (1, 10)
        np.testing.assert_array_equal(container.to_layout(SampleLayout.MONO), mono)

    def test_tensor_mono_round_trip(self) -> None:
        mono: torch.Tensor = torch.linspace(-1, 1, 10)
        container: TensorAudioContainer = TensorAudioContainer.from_layout(
            mono, 8000, SampleLayout.MONO
        )
        assert tuple(container.samples.shape) == (1, 10)
        torch.testing.assert_close(container.to_layout(SampleLayout.MONO), mono)

    def test_channel_first_is_unchanged(self) -> None:
        samples: NDArray[np.float32] = stereo_ramp(10)
        container: NumpyAudioContainer = NumpyAudioContainer.from_layout(
            samples, 8000, SampleLayout.CHANNEL_FIRST
        )
        assert container.to_layout(SampleLayout.CHANNEL_FIRST) is samples

    @pytest.mark.parametrize(
        ("layout", "shape"),
        [
            (SampleLayout.MONO, (1, 10)),
            (SampleLayout.CHANNEL_LAST, (10,)),
            (SampleLayout.CHANNEL_FIRST, (2, 3, 10)),
        ],
    )
    def test_wrong_dimensions(self, layout: SampleLayout, shape: tuple[int, ...]) -> None:
        with pytest.raises(AudioShapeError):
            NumpyAudioContainer.from_layout(np.zeros(shape, np.float32), 8000, layout)
        with pytest.raises(AudioShapeError):
            TensorAudioContainer.from_layout(torch.zeros(shape), 8000, layout)

    def test_mono_layout_needs_one_channel(self, backend: Backend) -> None:
        with pytest.raises(ChannelCountError):
            build(stereo_ramp(10), 8000, backend).to_layout(SampleLayout.MONO)

    def test_layouts_agree_across_backends(self) -> None:
        container: NumpyAudioContainer = NumpyAudioContainer(
            samples=stereo_ramp(10), sample_rate=8000
        )
        for layout in (SampleLayout.CHANNEL_FIRST, SampleLayout.CHANNEL_LAST):
            np.testing.assert_array_equal(
                container.to_tensor().to_layout(layout).numpy(), container.to_layout(layout)
            )
        mono: NumpyAudioContainer = container.select_channels([0])
        np.testing.assert_array_equal(
            mono.to_tensor().to_layout(SampleLayout.MONO).numpy(),
            mono.to_layout(SampleLayout.MONO),
        )
        np.testing.assert_array_equal(samples_of(mono), container.samples[:1])
