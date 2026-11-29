# audio_container

## Overview

In-memory waveform containers. Every public symbol is re-exported from
[\_\_init\_\_.py](__init__.py).

## Components

| Component | Description |
|-----------|-------------|
| [container.py](container.py) | `AudioContainer`: the interface and validation shared by every container |
| [container_registration.py](container_registration.py) | `ContainerRegistration`: the interface linking an array type to its container |
| [factory.py](factory.py) | `AudioContainerFactory`: builds the container of the first registration matching a raw array or tensor |
| [numpy/](numpy/README.md) | `NumpyAudioContainer` and its registration |
| [tensor/](tensor/README.md) | `TensorAudioContainer` and its registration (needs the `torch` extra) |
| [sample_format.py](sample_format.py) | `SampleFormat` enum: float32, float64, int16 and int32 with their full scale |
| [sample_layout.py](sample_layout.py) | `SampleLayout` enum: channel-first, channel-last and 1-D mono arrays |
| [padding_mode.py](padding_mode.py) | `PaddingMode` enum: constant, edge, reflect, symmetric and wrap padding |
| [time_rounding.py](time_rounding.py) | `TimeRounding` enum: nearest, floor or ceil conversion of seconds to sample indices |
| [sample_conversion/](sample_conversion/README.md) | `SampleConversionOptions`: integer scaling and out-of-range policy of format conversion |
| [resampling/](resampling/README.md) | `PolyphaseResampler`: filter window and boundary handling of resampling |
| [types.py](types.py) | `NumpySamples` and `TensorSamples` aliases |
| [errors/](errors/README.md) | Exceptions raised by containers |
