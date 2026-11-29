# sample_conversion

## Overview

Options of `AudioContainer.to_sample_format`, which converts samples between floating-point and
integer PCM formats.

## Components

| Component | Description |
|-----------|-------------|
| [options.py](options.py) | `SampleConversionOptions`: integer scaling and out-of-range policy |
| [integer_scaling.py](integer_scaling.py) | `IntegerScaling` enum: 2^(n-1) or 2^(n-1) - 1 as full scale |
| [out_of_range_policy.py](out_of_range_policy.py) | `OutOfRangePolicy` enum: clip or raise on samples outside [-1, 1] |
