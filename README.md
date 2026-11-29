# AudioContainer

## Overview

AudioContainer (`audio_container`) holds waveform samples in memory together with their sample
rate, behind one interface over two array libraries:

| Container | Samples | Device |
|-----------|---------|--------|
| `NumpyAudioContainer` | NumPy array | CPU |
| `TensorAudioContainer` | torch tensor | Any torch device |

Samples are always stored channel-first, `(channels, samples)`, in one of the `SampleFormat`
types: float32 or float64 in `[-1, 1]`, or int16 or int32 PCM. Channel-last and 1-D mono arrays
are converted only on request through `SampleLayout`, and `AudioContainerFactory` picks the
container for a raw array or tensor.

Containers convert between NumPy and torch, and offer the operations below. Every operation
returns a new container and behaves identically on both containers. On `TensorAudioContainer`,
`resample` filters on the CPU and returns a tensor detached from autograd; every other operation
stays on the tensor's device.

| Operation | Configurable through |
|-----------|----------------------|
| `to_sample_format` | `SampleConversionOptions`: full scale of `2^(n-1)` or `2^(n-1) - 1`, clip or raise outside `[-1, 1]` |
| `resample` | `PolyphaseResampler`: filter window or coefficients, boundary extension |
| `pad` | `PaddingMode`: constant (any value), edge, reflect, symmetric, wrap |
| `slice_samples`, `slice_seconds` | `TimeRounding`: nearest, floor or ceil sample of a time |
| `downmix_to_mono` | Per-channel weights, equal by default |
| `select_channels`, `upmix_from_mono`, `concatenate` | Arguments only |

## Installation

```bash
pip install .
```

`TensorAudioContainer` is the optional `torch` extra:

```bash
pip install '.[torch]'
```

## Usage

```python
import numpy as np

from audio_container import NumpyAudioContainer, SampleFormat, SampleLayout

interleaved = np.zeros((48000, 2), dtype=np.int16)  # (samples, channels)
audio = NumpyAudioContainer.from_layout(interleaved, 48000, SampleLayout.CHANNEL_LAST)

speech = (
    audio.to_sample_format(SampleFormat.FLOAT32)
    .downmix_to_mono()
    .resample(16000)
    .slice_seconds(0.25, 0.75)
)
print(speech, speech.duration_seconds)
mono_samples = speech.to_layout(SampleLayout.MONO)  # shape (samples,)
```

Choosing the container from the array type, and configuring an operation:

```python
import torch

from audio_container import (
    AudioContainerFactory,
    PaddingMode,
    PolyphaseResampler,
    Window,
    WindowFunction,
)

audio = AudioContainerFactory().build(torch.zeros(2, 44100), 44100)  # TensorAudioContainer
resampler = PolyphaseResampler(window=Window(WindowFunction.KAISER, 8.6))
padded = audio.resample(48000, resampler).pad(1024, 1024, PaddingMode.REFLECT)
```

Moving to torch and back:

```python
import torch

tensor_audio = speech.to_tensor(torch.device("cuda"))
padded = tensor_audio.pad(trailing_sample_count=800)
array_audio = padded.to_numpy()
```
