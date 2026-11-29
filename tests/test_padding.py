import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from audio_container import NumpySamples, PaddingMode, SampleFormat, TensorAudioContainer

from .conftest import Backend, Container, build, samples_of

SAMPLES = np.array([[1, 2, 3, 4], [-1, -2, -3, -4]], np.int16)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (PaddingMode.CONSTANT, [0, 0, 0, 1, 2, 3, 4, 0, 0, 0]),
        (PaddingMode.EDGE, [1, 1, 1, 1, 2, 3, 4, 4, 4, 4]),
        (PaddingMode.REFLECT, [4, 3, 2, 1, 2, 3, 4, 3, 2, 1]),
        (PaddingMode.SYMMETRIC, [3, 2, 1, 1, 2, 3, 4, 4, 3, 2]),
        (PaddingMode.WRAP, [2, 3, 4, 1, 2, 3, 4, 1, 2, 3]),
    ],
)
def test_modes(backend: Backend, mode: PaddingMode, expected: list[int]) -> None:
    padded: NumpySamples = samples_of(build(SAMPLES, 8000, backend).pad(3, 3, mode))
    np.testing.assert_array_equal(padded[0], expected)
    np.testing.assert_array_equal(padded[1], [-value for value in expected])
    assert padded.dtype == np.int16


@pytest.mark.parametrize("mode", list(PaddingMode))
@pytest.mark.parametrize("sample_format", list(SampleFormat))
@pytest.mark.parametrize(("leading", "trailing"), [(0, 2), (5, 0), (11, 13), (1, 1)])
def test_backends_agree(
    mode: PaddingMode,
    sample_format: SampleFormat,
    leading: int,
    trailing: int,
) -> None:
    samples: NumpySamples = (np.arange(10).reshape(2, 5) - 3).astype(sample_format.numpy_dtype)
    expected: Container = build(samples, 8000, Backend.NUMPY).pad(leading, trailing, mode)
    actual: Container = build(samples, 8000, Backend.TENSOR).pad(leading, trailing, mode)
    np.testing.assert_array_equal(samples_of(actual), expected.samples)
    assert expected.sample_count == 5 + leading + trailing


def test_padding_longer_than_audio_repeats(backend: Backend) -> None:
    padded: NumpySamples = samples_of(
        build(SAMPLES[:, :2], 8000, backend).pad(0, 5, PaddingMode.REFLECT)
    )
    np.testing.assert_array_equal(padded[0], [1, 2, 1, 2, 1, 2, 1])


def test_single_sample(backend: Backend) -> None:
    padded: NumpySamples = samples_of(
        build(SAMPLES[:, :1], 8000, backend).pad(2, 2, PaddingMode.REFLECT)
    )
    np.testing.assert_array_equal(padded[0], [1, 1, 1, 1, 1])


def test_constant_value(backend: Backend) -> None:
    padded: NumpySamples = samples_of(build(SAMPLES, 8000, backend).pad(1, 2, constant_value=-7))
    np.testing.assert_array_equal(padded[0], [-7, 1, 2, 3, 4, -7, -7])


def test_float_constant_value(backend: Backend) -> None:
    samples: NDArray[np.float32] = np.zeros((1, 2), np.float32)
    padded: NumpySamples = samples_of(build(samples, 8000, backend).pad(1, 0, constant_value=0.25))
    np.testing.assert_array_equal(padded, [[0.25, 0.0, 0.0]])


def test_empty_audio_constant(backend: Backend) -> None:
    padded: Container = build(np.zeros((2, 0), np.float32), 8000, backend).pad(2, 1)
    assert padded.sample_count == 3


def test_empty_audio_other_mode(backend: Backend) -> None:
    with pytest.raises(ValueError, match="without samples"):
        build(np.zeros((2, 0), np.float32), 8000, backend).pad(1, 1, PaddingMode.EDGE)


def test_constant_value_with_other_mode(backend: Backend) -> None:
    with pytest.raises(ValueError, match="constant_value"):
        build(SAMPLES, 8000, backend).pad(1, 1, PaddingMode.EDGE, constant_value=1)


@pytest.mark.parametrize("constant_value", [0.5, 40000.0, -40000.0])
def test_integer_constant_value_must_fit(backend: Backend, constant_value: float) -> None:
    with pytest.raises(ValueError, match="int16"):
        build(SAMPLES, 8000, backend).pad(1, 1, constant_value=constant_value)


@pytest.mark.parametrize("constant_value", [float("nan"), float("inf"), 1e39])
def test_float_constant_value_must_fit(backend: Backend, constant_value: float) -> None:
    samples: NDArray[np.float32] = np.zeros((1, 2), np.float32)
    with pytest.raises(ValueError, match="float32"):
        build(samples, 8000, backend).pad(1, 1, constant_value=constant_value)


def test_float64_takes_large_constant_value(backend: Backend) -> None:
    samples: NDArray[np.float64] = np.zeros((1, 2), np.float64)
    padded: NumpySamples = samples_of(build(samples, 8000, backend).pad(1, 0, constant_value=1e39))
    assert padded[0, 0] == 1e39


@pytest.mark.parametrize(("leading", "trailing"), [(-1, 0), (0, -1)])
def test_negative_padding(backend: Backend, leading: int, trailing: int) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build(SAMPLES, 8000, backend).pad(leading, trailing)


def test_no_padding_returns_self(backend: Backend) -> None:
    container: Container = build(SAMPLES, 8000, backend)
    assert container.pad(mode=PaddingMode.WRAP) is container


@pytest.mark.parametrize("mode", list(PaddingMode))
def test_stays_on_device(mode: PaddingMode) -> None:
    container: TensorAudioContainer = TensorAudioContainer(
        samples=torch.zeros((2, 4), device="meta"), sample_rate=8000
    )
    assert container.pad(2, 2, mode).samples.device.type == "meta"
