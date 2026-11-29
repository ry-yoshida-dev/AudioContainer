# resampling

## Overview

Sample rate conversion used by `AudioContainer.resample`, configurable in filter window and
boundary handling.

## Components

| Component | Description |
|-----------|-------------|
| [polyphase_resampler.py](polyphase_resampler.py) | `PolyphaseResampler`: polyphase FIR resampling with its window, boundary extension and constant |
| [window.py](window.py) | `Window`: a window function with its parameter |
| [window_function.py](window_function.py) | `WindowFunction` enum: Kaiser, Hann, Blackman and other filter windows |
| [boundary_extension.py](boundary_extension.py) | `BoundaryExtension` enum: values assumed beyond the ends while filtering |
