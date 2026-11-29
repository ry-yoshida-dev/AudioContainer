import numpy as np
import pytest

from audio_container import (
    IntegerScaling,
    SampleFormat,
    SampleLayout,
    TimeRounding,
    UnsupportedSampleFormatError,
)


@pytest.mark.parametrize(
    ("sample_format", "is_floating_point", "bit_depth"),
    [
        (SampleFormat.FLOAT32, True, 32),
        (SampleFormat.FLOAT64, True, 64),
        (SampleFormat.INT16, False, 16),
        (SampleFormat.INT32, False, 32),
    ],
)
def test_format_properties(
    sample_format: SampleFormat, is_floating_point: bool, bit_depth: int
) -> None:
    assert sample_format.is_floating_point is is_floating_point
    assert sample_format.bit_depth == bit_depth
    assert sample_format.numpy_dtype == np.dtype(sample_format.value)


@pytest.mark.parametrize("sample_format", [SampleFormat.INT16, SampleFormat.INT32])
def test_integer_bounds(sample_format: SampleFormat) -> None:
    information: np.iinfo[np.int16 | np.int32] = np.iinfo(sample_format.value)
    assert sample_format.integer_minimum == information.min
    assert sample_format.integer_maximum == information.max


@pytest.mark.parametrize("sample_format", [SampleFormat.FLOAT32, SampleFormat.FLOAT64])
def test_integer_bounds_of_floats(sample_format: SampleFormat) -> None:
    with pytest.raises(UnsupportedSampleFormatError):
        _: int = sample_format.integer_minimum
    with pytest.raises(UnsupportedSampleFormatError):
        _ = sample_format.integer_maximum


@pytest.mark.parametrize("sample_format", [SampleFormat.FLOAT32, SampleFormat.FLOAT64])
def test_floating_point_maximum(sample_format: SampleFormat) -> None:
    assert sample_format.floating_point_maximum == float(np.finfo(sample_format.value).max)


@pytest.mark.parametrize("sample_format", [SampleFormat.INT16, SampleFormat.INT32])
def test_floating_point_maximum_of_integers(sample_format: SampleFormat) -> None:
    with pytest.raises(UnsupportedSampleFormatError):
        _: float = sample_format.floating_point_maximum


@pytest.mark.parametrize(
    ("scaling", "sample_format", "full_scale"),
    [
        (IntegerScaling.POWER_OF_TWO, SampleFormat.FLOAT32, 1),
        (IntegerScaling.MAXIMUM_VALUE, SampleFormat.FLOAT64, 1),
        (IntegerScaling.POWER_OF_TWO, SampleFormat.INT16, 32768),
        (IntegerScaling.MAXIMUM_VALUE, SampleFormat.INT16, 32767),
        (IntegerScaling.POWER_OF_TWO, SampleFormat.INT32, 2**31),
        (IntegerScaling.MAXIMUM_VALUE, SampleFormat.INT32, 2**31 - 1),
    ],
)
def test_full_scale(scaling: IntegerScaling, sample_format: SampleFormat, full_scale: int) -> None:
    assert scaling.full_scale(sample_format) == full_scale


@pytest.mark.parametrize("sample_format", list(SampleFormat))
def test_numpy_dtype_round_trip(sample_format: SampleFormat) -> None:
    assert SampleFormat.from_numpy_dtype(sample_format.numpy_dtype) is sample_format


@pytest.mark.parametrize("sample_format", list(SampleFormat))
def test_numpy_dtype_ignores_byte_order(sample_format: SampleFormat) -> None:
    swapped: np.dtype[np.generic] = sample_format.numpy_dtype.newbyteorder("S")
    assert SampleFormat.from_numpy_dtype(swapped) is sample_format


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.int64, np.float16, np.complex64])
def test_unsupported_numpy_dtype(dtype: type[np.generic]) -> None:
    with pytest.raises(UnsupportedSampleFormatError):
        SampleFormat.from_numpy_dtype(np.dtype(dtype))


@pytest.mark.parametrize(
    ("layout", "dimension_count"),
    [(SampleLayout.CHANNEL_FIRST, 2), (SampleLayout.CHANNEL_LAST, 2), (SampleLayout.MONO, 1)],
)
def test_layout_dimension_count(layout: SampleLayout, dimension_count: int) -> None:
    assert layout.dimension_count == dimension_count


@pytest.mark.parametrize(
    ("rounding", "seconds", "index"),
    [
        (TimeRounding.NEAREST, 0.26, 3),
        (TimeRounding.FLOOR, 0.29, 2),
        (TimeRounding.CEIL, 0.21, 3),
        (TimeRounding.FLOOR, 0.3, 3),
        (TimeRounding.CEIL, 0.3, 3),
        (TimeRounding.NEAREST, 0.25, 2),
    ],
)
def test_time_rounding(rounding: TimeRounding, seconds: float, index: int) -> None:
    assert rounding.sample_index(seconds, 10) == index


@pytest.mark.parametrize("seconds", [float("nan"), float("inf")])
def test_time_rounding_rejects_non_finite(seconds: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        TimeRounding.NEAREST.sample_index(seconds, 10)
