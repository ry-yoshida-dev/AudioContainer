from typing import Literal, cast

import numpy as np
import pytest
import scipy.signal

from audio_container import (
    BoundaryExtension,
    PolyphaseResampler,
    SampleFormat,
    UnsupportedSampleFormatError,
    Window,
    WindowFunction,
)

from .conftest import Backend, build, samples_of


def noise(sample_count: int) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    return np.random.default_rng(0).uniform(-1, 1, size=(2, sample_count))


def scipy_resample_with_extension(
    samples: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    up: int,
    down: int,
    extension: BoundaryExtension,
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    # scipy-stubs lags the runtime, which also takes smooth, antisymmetric, antireflect.
    padtype = cast(Literal["constant"], extension.value)
    return scipy.signal.resample_poly(samples, up, down, axis=1, padtype=padtype)


@pytest.mark.parametrize("function", list(WindowFunction))
def test_every_window_matches_scipy(backend: Backend, function: WindowFunction) -> None:
    parameter = {"beta": 8.6, "standard_deviation": 7.0, "alpha": 0.5}.get(
        function.parameter_name or "", 3.0 if function is WindowFunction.DPSS else 80.0
    )
    window = Window(function, None if function.parameter_name is None else parameter)
    samples = noise(200)
    resampled = build(samples, 48000, backend).resample(32000, PolyphaseResampler(window=window))
    expected = scipy.signal.resample_poly(samples, 2, 3, axis=1, window=window.to_scipy())
    np.testing.assert_allclose(samples_of(resampled), expected, atol=1e-12)


@pytest.mark.parametrize("extension", list(BoundaryExtension))
def test_every_boundary_extension_matches_scipy(
    backend: Backend, extension: BoundaryExtension
) -> None:
    samples = noise(200) + 0.5
    resampler = PolyphaseResampler(boundary_extension=extension)
    resampled = build(samples, 16000, backend).resample(24000, resampler)
    expected = scipy_resample_with_extension(samples, 3, 2, extension)
    np.testing.assert_allclose(samples_of(resampled), expected, atol=1e-12)


@pytest.mark.parametrize(
    "extension",
    [BoundaryExtension.SMOOTH, BoundaryExtension.ANTISYMMETRIC, BoundaryExtension.ANTIREFLECT],
)
def test_extensions_missing_from_stubs_reach_scipy(
    backend: Backend, extension: BoundaryExtension
) -> None:
    samples = noise(200) + 0.5
    container = build(samples, 16000, backend)
    resampled = samples_of(
        container.resample(24000, PolyphaseResampler(boundary_extension=extension))
    )
    expected = scipy_resample_with_extension(samples, 3, 2, extension)
    np.testing.assert_allclose(resampled, expected, atol=1e-12)
    # The edges differ from the default zero extension, so the mode is not silently ignored.
    assert np.abs(resampled - samples_of(container.resample(24000))).max() > 1e-2


def test_default_matches_scipy_default(backend: Backend) -> None:
    samples = noise(300)
    resampled = build(samples, 44100, backend).resample(16000)
    expected = scipy.signal.resample_poly(samples, 160, 441, axis=1)
    np.testing.assert_allclose(samples_of(resampled), expected, atol=1e-12)


def test_constant_value(backend: Backend) -> None:
    samples = np.ones((1, 100))
    resampler = PolyphaseResampler(constant_value=1.0)
    resampled = samples_of(build(samples, 8000, backend).resample(16000, resampler))
    np.testing.assert_allclose(resampled, 1.0, atol=1e-3)
    silent_edges = samples_of(build(samples, 8000, backend).resample(16000))
    assert np.abs(silent_edges - 1.0).max() > 1e-2


def test_filter_coefficients(backend: Backend) -> None:
    coefficients = scipy.signal.firwin(41, 1 / 3, window="hann")
    samples = noise(150)
    resampled = build(samples, 48000, backend).resample(
        32000, PolyphaseResampler(window=coefficients)
    )
    expected = scipy.signal.resample_poly(samples, 2, 3, axis=1, window=coefficients)
    np.testing.assert_allclose(samples_of(resampled), expected, atol=1e-12)


def test_filter_coefficients_keep_float32(backend: Backend) -> None:
    coefficients = scipy.signal.firwin(41, 1 / 3, window="hann")
    container = build(noise(150).astype(np.float32), 48000, backend)
    resampled = container.resample(32000, PolyphaseResampler(window=coefficients))
    assert resampled.sample_format is SampleFormat.FLOAT32


def test_window_changes_result(backend: Backend) -> None:
    samples = noise(200)
    container = build(samples, 48000, backend)
    boxcar = PolyphaseResampler(window=Window(WindowFunction.BOXCAR))
    assert not np.allclose(
        samples_of(container.resample(16000)), samples_of(container.resample(16000, boxcar))
    )


class TestValidation:
    def test_window_needs_parameter(self) -> None:
        with pytest.raises(ValueError, match="beta"):
            Window(WindowFunction.KAISER)

    def test_window_rejects_parameter(self) -> None:
        with pytest.raises(ValueError, match="no parameter"):
            Window(WindowFunction.HANN, 1.0)

    def test_window_parameter_must_be_finite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            Window(WindowFunction.TUKEY, float("nan"))

    @pytest.mark.parametrize("coefficients", [np.zeros(0), np.zeros((3, 3)), np.array([np.inf])])
    def test_invalid_coefficients(
        self, coefficients: np.ndarray[tuple[int, ...], np.dtype[np.float64]]
    ) -> None:
        with pytest.raises(ValueError, match="Filter coefficients"):
            PolyphaseResampler(window=coefficients)

    def test_constant_value_needs_constant_extension(self) -> None:
        with pytest.raises(ValueError, match="constant_value"):
            PolyphaseResampler(boundary_extension=BoundaryExtension.EDGE, constant_value=1.0)

    def test_constant_value_must_be_finite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            PolyphaseResampler(constant_value=float("inf"))

    def test_resampler_rejects_integers(self) -> None:
        with pytest.raises(UnsupportedSampleFormatError):
            PolyphaseResampler().resample(np.zeros((1, 8), np.int16), 1, 2)

    @pytest.mark.parametrize(("up", "down"), [(0, 1), (1, 0)])
    def test_resampler_rejects_non_positive_factors(self, up: int, down: int) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            PolyphaseResampler().resample(np.zeros((1, 8), np.float32), up, down)
