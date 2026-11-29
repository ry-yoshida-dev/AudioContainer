# tests

## Overview

Pytest suite. Container behavior is tested against both implementations through the `backend`
fixture, which builds every container from NumPy samples and reads it back as NumPy.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](conftest.py) | `backend` parametrization and sample builders |
| [test_sample_format.py](test_sample_format.py) | `SampleFormat`, `IntegerScaling`, `SampleLayout` and `TimeRounding` |
| [test_construction.py](test_construction.py) | Validation, properties and layout conversion |
| [test_sample_format_conversion.py](test_sample_format_conversion.py) | Scaling conventions, clipping policy, rounding and round trips between formats |
| [test_structure.py](test_structure.py) | Slicing, concatenation and channel operations |
| [test_padding.py](test_padding.py) | Every padding mode, NumPy and torch parity and validation |
| [test_resampling.py](test_resampling.py) | Output length, frequency preservation and format of resampling |
| [test_resampling_options.py](test_resampling_options.py) | Windows, filter coefficients and boundary extensions against SciPy |
| [test_factory.py](test_factory.py) | `AudioContainerFactory` dispatch, custom registrations and lazy torch |
| [test_backend_conversion.py](test_backend_conversion.py) | NumPy and torch conversion, devices and the optional extra |
