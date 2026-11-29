import math

import numpy as np
import pytest
from numpy.typing import NDArray

from audio_container import NumpySamples, SampleFormat, UnsupportedSampleFormatError

from .conftest import Backend, Container, build, samples_of


def sine(
    frequency: float, sample_rate: int, sample_count: int
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    time: NDArray[np.float64] = np.arange(sample_count) / sample_rate
    return np.stack(
        [np.sin(2 * np.pi * frequency * time), 0.5 * np.cos(2 * np.pi * frequency * time)]
    )


def peak_frequency(
    samples: np.ndarray[tuple[int, ...], np.dtype[np.generic]], sample_rate: int
) -> float:
    spectrum: NDArray[np.float64] = np.abs(
        np.fft.rfft(samples.astype(np.float64) * np.hanning(samples.shape[-1]))
    )
    frequencies: NDArray[np.float64] = np.fft.rfftfreq(samples.shape[-1], 1 / sample_rate)
    return float(frequencies[np.argmax(spectrum)])


@pytest.mark.parametrize(
    ("source_rate", "target_rate"), [(48000, 16000), (44100, 48000), (8000, 22050), (16000, 44100)]
)
def test_length_and_rate(backend: Backend, source_rate: int, target_rate: int) -> None:
    sample_count: int = 10007
    resampled: Container = build(
        sine(440, source_rate, sample_count), source_rate, backend
    ).resample(target_rate)
    assert resampled.sample_rate == target_rate
    assert resampled.channel_count == 2
    assert resampled.sample_count == math.ceil(sample_count * target_rate / source_rate)


@pytest.mark.parametrize(("source_rate", "target_rate"), [(48000, 16000), (44100, 48000)])
def test_frequency_is_preserved(backend: Backend, source_rate: int, target_rate: int) -> None:
    frequency: float = 1000.0
    resampled: Container = build(
        sine(frequency, source_rate, source_rate), source_rate, backend
    ).resample(target_rate)
    samples: NumpySamples = samples_of(resampled)
    for channel in samples:
        assert abs(peak_frequency(channel, target_rate) - frequency) <= 1.0
    # Away from the edges the waveform matches the ideal sine at the new rate.
    expected: NDArray[np.float64] = sine(frequency, target_rate, resampled.sample_count)
    interior: slice[int, int, None] = slice(100, -100)
    np.testing.assert_allclose(samples[:, interior], expected[:, interior], atol=1e-3)


def test_frequencies_above_new_nyquist_are_removed(backend: Backend) -> None:
    resampled: Container = build(sine(7000, 48000, 48000), 48000, backend).resample(8000)
    interior: NumpySamples = samples_of(resampled)[:, 100:-100]
    assert np.abs(interior).max() < 1e-2


@pytest.mark.parametrize("sample_format", [SampleFormat.FLOAT32, SampleFormat.FLOAT64])
def test_format_is_preserved(backend: Backend, sample_format: SampleFormat) -> None:
    samples: NumpySamples = sine(440, 16000, 1600).astype(sample_format.numpy_dtype)
    resampled: Container = build(samples, 16000, backend).resample(8000)
    assert resampled.sample_format is sample_format


def test_backends_agree() -> None:
    samples: NDArray[np.float32] = sine(440, 44100, 4410).astype(np.float32)
    np.testing.assert_allclose(
        samples_of(build(samples, 44100, Backend.TENSOR).resample(16000)),
        build(samples, 44100, Backend.NUMPY).resample(16000).samples,
        atol=1e-6,
    )


def test_same_rate_returns_self(backend: Backend) -> None:
    container: Container = build(sine(440, 16000, 160).astype(np.float32), 16000, backend)
    assert container.resample(16000) is container


def test_empty_audio(backend: Backend) -> None:
    resampled: Container = build(np.zeros((2, 0), np.float32), 16000, backend).resample(8000)
    assert resampled.sample_count == 0
    assert resampled.sample_rate == 8000


def test_rejects_integers(backend: Backend) -> None:
    with pytest.raises(UnsupportedSampleFormatError):
        build(np.zeros((1, 16), np.int16), 16000, backend).resample(8000)


@pytest.mark.parametrize("sample_rate", [0, -8000])
def test_rejects_non_positive_rate(backend: Backend, sample_rate: int) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        build(np.zeros((1, 16), np.float32), 16000, backend).resample(sample_rate)
