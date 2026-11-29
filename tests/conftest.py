from enum import Enum

import numpy as np
import pytest
from numpy.typing import NDArray

from audio_container import NumpyAudioContainer, NumpySamples, TensorAudioContainer

type Container = NumpyAudioContainer | TensorAudioContainer


class Backend(Enum):
    """Array library a test container holds its samples in."""

    NUMPY = "numpy"
    TENSOR = "tensor"


@pytest.fixture(params=list(Backend), ids=lambda backend: backend.value)
def backend(request: pytest.FixtureRequest) -> Backend:
    """
    Parametrize a test over every container implementation.

    Returns
    -------
    Backend
        Backend under test.
    """
    selected_backend: Backend = request.param
    return selected_backend


def build(samples: NumpySamples, sample_rate: int, backend: Backend) -> Container:
    """
    Build a container of a backend from channel-first NumPy samples.

    Parameters
    ----------
    samples : NumpySamples
        Samples of shape ``(channels, samples)``.
    sample_rate : int
        Samples per second per channel.
    backend : Backend
        Container implementation.

    Returns
    -------
    Container
        The container.
    """
    container: NumpyAudioContainer = NumpyAudioContainer(samples=samples, sample_rate=sample_rate)
    match backend:
        case Backend.NUMPY:
            return container
        case Backend.TENSOR:
            return container.to_tensor()


def samples_of(container: Container) -> NumpySamples:
    """
    Return the samples of any container as a NumPy array.

    Parameters
    ----------
    container : Container
        Container to read.

    Returns
    -------
    NumpySamples
        The samples, channel-first.
    """
    return container.to_numpy().samples


def stereo_ramp(sample_count: int) -> NDArray[np.float32]:
    """
    Build stereo float32 samples whose values identify their positions.

    Parameters
    ----------
    sample_count : int
        Samples per channel.

    Returns
    -------
    NDArray[np.float32]
        Channel 0 rises from 0 and channel 1 is its negation.
    """
    ramp: NDArray[np.float32] = np.arange(sample_count, dtype=np.float32) / np.float32(
        max(sample_count, 1)
    )
    return np.stack([ramp, -ramp])
