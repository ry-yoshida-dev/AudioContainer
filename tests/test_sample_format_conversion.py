import numpy as np
import pytest
from numpy.typing import NDArray

from audio_container import (
    IntegerScaling,
    NonFiniteSampleError,
    NumpySamples,
    OutOfRangePolicy,
    SampleConversionOptions,
    SampleFormat,
    SampleOverflowError,
)

from .conftest import Backend, Container, build, samples_of

INT16_EXTREMES = np.array([[-32768, -32767, -1, 0, 1, 32766, 32767]], np.int16)
INT32_EXTREMES = np.array([[-(2**31), -(2**31) + 1, -1, 0, 1, 2**31 - 2, 2**31 - 1]], np.int32)


def convert(samples: NumpySamples, target: SampleFormat, backend: Backend) -> NumpySamples:
    converted: Container = build(samples, 8000, backend).to_sample_format(target)
    assert converted.sample_format is target
    return samples_of(converted)


class TestScaling:
    def test_int16_to_float(self, backend: Backend) -> None:
        converted: NumpySamples = convert(INT16_EXTREMES, SampleFormat.FLOAT32, backend)
        np.testing.assert_array_equal(converted, INT16_EXTREMES / np.float32(32768))
        assert converted.dtype == np.float32
        assert converted.min() == -1.0

    def test_int32_to_float64(self, backend: Backend) -> None:
        converted: NumpySamples = convert(INT32_EXTREMES, SampleFormat.FLOAT64, backend)
        np.testing.assert_array_equal(converted, INT32_EXTREMES / 2.0**31)

    def test_float_to_int16(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.array([[-1.0, -0.5, 0.0, 0.5, 1.0]], np.float32)
        converted: NumpySamples = convert(samples, SampleFormat.INT16, backend)
        np.testing.assert_array_equal(converted, [[-32768, -16384, 0, 16384, 32767]])

    @pytest.mark.parametrize("source", [SampleFormat.FLOAT32, SampleFormat.FLOAT64])
    def test_float_to_int32_extremes(self, backend: Backend, source: SampleFormat) -> None:
        samples: NumpySamples = np.array([[-1.0, 0.0, 1.0]], source.numpy_dtype)
        converted: NumpySamples = convert(samples, SampleFormat.INT32, backend)
        np.testing.assert_array_equal(converted, [[-(2**31), 0, 2**31 - 1]])

    def test_float_clipping(self, backend: Backend) -> None:
        samples: NDArray[np.float64] = np.array([[-3.0, -1.0001, 1.0001, 3.0]], np.float64)
        converted: NumpySamples = convert(samples, SampleFormat.INT16, backend)
        np.testing.assert_array_equal(converted, [[-32768, -32768, 32767, 32767]])

    def test_float_rounds_half_to_even(self, backend: Backend) -> None:
        samples: NDArray[np.float64] = np.array([[0.5, 1.5, 2.5, -0.5, -1.5]], np.float64) / 32768
        converted: NumpySamples = convert(samples, SampleFormat.INT16, backend)
        np.testing.assert_array_equal(converted, [[0, 2, 2, 0, -2]])

    def test_float_to_float_casts_without_clipping(self, backend: Backend) -> None:
        samples: NDArray[np.float64] = np.array([[-2.0, 0.25, 2.0]], np.float64)
        converted: NumpySamples = convert(samples, SampleFormat.FLOAT32, backend)
        np.testing.assert_array_equal(converted, samples.astype(np.float32))
        assert converted.dtype == np.float32

    def test_int16_to_int32(self, backend: Backend) -> None:
        converted: NumpySamples = convert(INT16_EXTREMES, SampleFormat.INT32, backend)
        np.testing.assert_array_equal(converted, INT16_EXTREMES.astype(np.int64) * 65536)

    def test_int32_to_int16_rounds_half_to_even_and_clips(self, backend: Backend) -> None:
        samples: NDArray[np.int32] = np.array(
            [[32768, 98304, 163840, -32768, -98304, 32767, 32769, 2**31 - 1, -(2**31)]], np.int32
        )
        converted: NumpySamples = convert(samples, SampleFormat.INT16, backend)
        np.testing.assert_array_equal(converted, [[0, 2, 2, 0, -2, 0, 1, 32767, -32768]])

    def test_integer_paths_agree_with_float64(self, backend: Backend) -> None:
        rng: np.random.Generator = np.random.default_rng(0)
        samples: NDArray[np.int32] = rng.integers(-(2**31), 2**31, size=(2, 1000), dtype=np.int32)
        direct: NumpySamples = convert(samples, SampleFormat.INT16, backend)
        through_float: NumpySamples = convert(
            convert(samples, SampleFormat.FLOAT64, Backend.NUMPY), SampleFormat.INT16, backend
        )
        np.testing.assert_array_equal(direct, through_float)


class TestRoundTrip:
    @pytest.mark.parametrize("intermediate", [SampleFormat.FLOAT32, SampleFormat.FLOAT64])
    def test_int16_through_float(self, backend: Backend, intermediate: SampleFormat) -> None:
        round_trip: NumpySamples = convert(
            convert(INT16_EXTREMES, intermediate, backend), SampleFormat.INT16, backend
        )
        np.testing.assert_array_equal(round_trip, INT16_EXTREMES)

    def test_int32_through_float64(self, backend: Backend) -> None:
        round_trip: NumpySamples = convert(
            convert(INT32_EXTREMES, SampleFormat.FLOAT64, backend), SampleFormat.INT32, backend
        )
        np.testing.assert_array_equal(round_trip, INT32_EXTREMES)

    def test_int16_through_int32(self, backend: Backend) -> None:
        round_trip: NumpySamples = convert(
            convert(INT16_EXTREMES, SampleFormat.INT32, backend), SampleFormat.INT16, backend
        )
        np.testing.assert_array_equal(round_trip, INT16_EXTREMES)

    def test_float_through_int16_within_half_step(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.linspace(-1, 1 - 1 / 32768, 1001, dtype=np.float32)[
            np.newaxis
        ]
        round_trip: NumpySamples = convert(
            convert(samples, SampleFormat.INT16, backend), SampleFormat.FLOAT32, backend
        )
        assert np.abs(round_trip.astype(np.float64) - samples).max() <= 0.5 / 32768

    def test_backends_agree(self) -> None:
        rng: np.random.Generator = np.random.default_rng(1)
        samples: NDArray[np.float32] = rng.uniform(-1.2, 1.2, size=(2, 1000)).astype(np.float32)
        for target in SampleFormat:
            np.testing.assert_array_equal(
                convert(samples, target, Backend.NUMPY), convert(samples, target, Backend.TENSOR)
            )


class TestValidation:
    def test_same_format_returns_self(self, backend: Backend) -> None:
        container: Container = build(np.zeros((1, 4), np.float32), 8000, backend)
        assert container.to_sample_format(SampleFormat.FLOAT32) is container

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("target", [SampleFormat.INT16, SampleFormat.INT32])
    def test_non_finite_to_integer(
        self, backend: Backend, value: float, target: SampleFormat
    ) -> None:
        container: Container = build(np.array([[0.0, value]], np.float32), 8000, backend)
        with pytest.raises(NonFiniteSampleError):
            container.to_sample_format(target)

    def test_non_finite_between_floats_is_kept(self, backend: Backend) -> None:
        container: Container = build(np.array([[np.nan, np.inf]], np.float32), 8000, backend)
        converted: NumpySamples = samples_of(container.to_sample_format(SampleFormat.FLOAT64))
        assert np.isnan(converted[0, 0])
        assert np.isinf(converted[0, 1])

    def test_sample_rate_is_kept(self, backend: Backend) -> None:
        container: Container = build(np.zeros((1, 4), np.float32), 44100, backend)
        assert container.to_sample_format(SampleFormat.INT16).sample_rate == 44100


MAXIMUM_VALUE = SampleConversionOptions(integer_scaling=IntegerScaling.MAXIMUM_VALUE)


def convert_with(
    samples: NumpySamples,
    target: SampleFormat,
    backend: Backend,
    options: SampleConversionOptions,
) -> NumpySamples:
    return samples_of(build(samples, 8000, backend).to_sample_format(target, options))


class TestMaximumValueScaling:
    def test_float_to_int16_is_symmetric(self, backend: Backend) -> None:
        samples: NDArray[np.float64] = np.array([[-1.0, -0.5, 0.0, 0.5, 1.0]], np.float64)
        converted: NumpySamples = convert_with(samples, SampleFormat.INT16, backend, MAXIMUM_VALUE)
        np.testing.assert_array_equal(converted, [[-32767, -16384, 0, 16384, 32767]])

    def test_int16_to_float(self, backend: Backend) -> None:
        converted: NumpySamples = convert_with(
            INT16_EXTREMES, SampleFormat.FLOAT64, backend, MAXIMUM_VALUE
        )
        np.testing.assert_array_equal(converted, INT16_EXTREMES / 32767.0)
        assert converted.max() == 1.0

    def test_float_to_int32_extremes(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.array([[-1.0, 1.0]], np.float32)
        converted: NumpySamples = convert_with(samples, SampleFormat.INT32, backend, MAXIMUM_VALUE)
        np.testing.assert_array_equal(converted, [[-(2**31) + 1, 2**31 - 1]])

    def test_int16_to_int32(self, backend: Backend) -> None:
        converted: NumpySamples = convert_with(
            INT16_EXTREMES, SampleFormat.INT32, backend, MAXIMUM_VALUE
        )
        expected: NDArray[np.float64] = np.clip(
            np.rint(INT16_EXTREMES.astype(np.float64) * (2**31 - 1) / 32767), -(2**31), 2**31 - 1
        )
        np.testing.assert_array_equal(converted, expected)
        assert converted[0, -1] == 2**31 - 1

    def test_int32_to_int16(self, backend: Backend) -> None:
        converted: NumpySamples = convert_with(
            INT32_EXTREMES, SampleFormat.INT16, backend, MAXIMUM_VALUE
        )
        expected: NDArray[np.float64] = np.clip(
            np.rint(INT32_EXTREMES.astype(np.float64) * 32767 / (2**31 - 1)), -32768, 32767
        )
        np.testing.assert_array_equal(converted, expected)

    def test_int16_round_trip(self, backend: Backend) -> None:
        through_float: NumpySamples = convert_with(
            INT16_EXTREMES, SampleFormat.FLOAT64, backend, MAXIMUM_VALUE
        )
        round_trip: NumpySamples = convert_with(
            through_float, SampleFormat.INT16, backend, MAXIMUM_VALUE
        )
        np.testing.assert_array_equal(round_trip[0, 1:], INT16_EXTREMES[0, 1:])
        assert round_trip[0, 0] == -32767

    def test_backends_agree(self) -> None:
        rng: np.random.Generator = np.random.default_rng(2)
        floats: NDArray[np.float64] = rng.uniform(-1.1, 1.1, size=(2, 500))
        integers: NDArray[np.int32] = rng.integers(-(2**31), 2**31, size=(2, 500), dtype=np.int32)
        for samples in (floats, integers):
            for target in SampleFormat:
                np.testing.assert_array_equal(
                    convert_with(samples, target, Backend.NUMPY, MAXIMUM_VALUE),
                    convert_with(samples, target, Backend.TENSOR, MAXIMUM_VALUE),
                )


class TestOutOfRangePolicy:
    RAISE = SampleConversionOptions(out_of_range=OutOfRangePolicy.RAISE)

    @pytest.mark.parametrize("value", [1.0001, -1.5])
    def test_raise(self, backend: Backend, value: float) -> None:
        container: Container = build(np.array([[0.0, value]], np.float32), 8000, backend)
        with pytest.raises(SampleOverflowError):
            container.to_sample_format(SampleFormat.INT16, self.RAISE)

    def test_raise_accepts_full_range(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.array([[-1.0, 1.0]], np.float32)
        converted: NumpySamples = convert_with(samples, SampleFormat.INT16, backend, self.RAISE)
        np.testing.assert_array_equal(converted, [[-32768, 32767]])

    def test_raise_accepts_empty_audio(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.zeros((1, 0), np.float32)
        assert convert_with(samples, SampleFormat.INT16, backend, self.RAISE).shape == (1, 0)

    def test_float_targets_ignore_policy(self, backend: Backend) -> None:
        samples: NDArray[np.float32] = np.array([[2.0]], np.float32)
        converted: NumpySamples = convert_with(samples, SampleFormat.FLOAT64, backend, self.RAISE)
        np.testing.assert_array_equal(converted, [[2.0]])
