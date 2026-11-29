# tensor

## Overview

The torch implementation: samples held in a tensor on any torch device. It needs the optional
`torch` extra, so the container is imported only on first access, and the registration matches
tensors without importing torch.

## Components

| Component | Description |
|-----------|-------------|
| [container.py](container.py) | `TensorAudioContainer`: the `AudioContainer` over a torch tensor |
| [container_registration.py](container_registration.py) | `TensorContainerRegistration`: lets `AudioContainerFactory` build it from torch tensors |
