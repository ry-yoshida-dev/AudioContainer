# numpy

## Overview

The NumPy implementation: samples held in a NumPy array on the CPU.

## Components

| Component | Description |
|-----------|-------------|
| [container.py](container.py) | `NumpyAudioContainer`: the `AudioContainer` over a NumPy array |
| [container_registration.py](container_registration.py) | `NumpyContainerRegistration`: lets `AudioContainerFactory` build it from NumPy arrays |
