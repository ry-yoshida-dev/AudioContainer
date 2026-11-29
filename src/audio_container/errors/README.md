# errors

## Overview

Exceptions raised by containers. Each one derives from the built-in exception that matches its
kind, so callers can catch either the specific type or the built-in one.

## Components

| Component | Description |
|-----------|-------------|
| [audio_shape.py](audio_shape.py) | `AudioShapeError` (`ValueError`): samples with the wrong dimensions or no channels |
| [unsupported_sample_format.py](unsupported_sample_format.py) | `UnsupportedSampleFormatError` (`TypeError`): a data type outside `SampleFormat`, or integer samples where floats are needed |
| [sample_range.py](sample_range.py) | `SampleRangeError` (`IndexError`): a sample or time range outside the audio |
| [channel_index.py](channel_index.py) | `ChannelIndexError` (`IndexError`): a channel index outside the audio |
| [channel_count.py](channel_count.py) | `ChannelCountError` (`ValueError`): an operation that needs another channel count, such as mono |
| [incompatible_audio.py](incompatible_audio.py) | `IncompatibleAudioError` (`ValueError`): concatenating audio that differs in rate, channels, format or device |
| [non_finite_sample.py](non_finite_sample.py) | `NonFiniteSampleError` (`ValueError`): NaN or infinite samples converted to integer PCM |
| [sample_overflow.py](sample_overflow.py) | `SampleOverflowError` (`ValueError`): samples outside `[-1, 1]` converted to integer PCM when clipping is forbidden |
| [unsupported_sample_type.py](unsupported_sample_type.py) | `UnsupportedSampleTypeError` (`TypeError`): an array type no registered container holds |
