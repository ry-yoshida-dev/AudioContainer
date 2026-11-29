import subprocess
import sys
from dataclasses import dataclass
from typing import cast, override

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from audio_container import (
    AudioContainer,
    AudioContainerFactory,
    ContainerRegistration,
    NumpyAudioContainer,
    NumpyContainerRegistration,
    SampleLayout,
    TensorAudioContainer,
    TensorContainerRegistration,
    UnsupportedSampleTypeError,
)

from .conftest import stereo_ramp


@dataclass(frozen=True)
class ListRegistration(ContainerRegistration):
    """Holds nested lists of floats in a NumPy container."""

    @override
    def matches(self, samples: object) -> bool:
        return isinstance(samples, list)

    @override
    def build(self, samples: object, sample_rate: int, layout: SampleLayout) -> object:
        if not isinstance(samples, list):
            raise UnsupportedSampleTypeError("Expected a list")
        array: NDArray[np.float32] = np.asarray(
            cast("list[list[float]]", samples), dtype=np.float32
        )
        return NumpyAudioContainer.from_layout(array, sample_rate, layout)


def test_builds_numpy_container() -> None:
    container: NumpyAudioContainer = AudioContainerFactory().build(stereo_ramp(10), 8000)
    assert isinstance(container, NumpyAudioContainer)
    assert container.channel_count == 2


def test_builds_tensor_container() -> None:
    container: TensorAudioContainer = AudioContainerFactory().build(torch.zeros((3, 10)), 8000)
    assert isinstance(container, TensorAudioContainer)
    assert container.channel_count == 3


def test_applies_layout() -> None:
    factory: AudioContainerFactory = AudioContainerFactory()
    assert factory.build(np.zeros(10, np.float32), 8000, SampleLayout.MONO).channel_count == 1
    channel_last: TensorAudioContainer = factory.build(
        torch.zeros((10, 2)), 8000, SampleLayout.CHANNEL_LAST
    )
    assert channel_last.channel_count == 2
    assert channel_last.sample_count == 10


def test_rejects_unregistered_type() -> None:
    with pytest.raises(UnsupportedSampleTypeError, match="list"):
        AudioContainerFactory().build([[0.0, 1.0]], 8000)


def test_added_registration() -> None:
    factory: AudioContainerFactory = AudioContainerFactory().with_registrations(
        [ListRegistration()]
    )
    container: AudioContainer[list[list[float]]] = factory.build([[0.0, 0.5], [0.25, 1.0]], 8000)
    assert isinstance(container, NumpyAudioContainer)
    np.testing.assert_array_equal(container.samples, [[0.0, 0.5], [0.25, 1.0]])
    assert isinstance(factory.build(stereo_ramp(4), 8000), NumpyAudioContainer)


def test_earlier_registration_takes_priority() -> None:
    @dataclass(frozen=True)
    class AnythingRegistration(ListRegistration):
        @override
        def matches(self, samples: object) -> bool:
            return True

        @override
        def build(self, samples: object, sample_rate: int, layout: SampleLayout) -> object:
            return "custom"

    factory: AudioContainerFactory = AudioContainerFactory().with_registrations(
        [AnythingRegistration()]
    )
    result: object = factory.build(stereo_ramp(4), 8000)
    assert result == "custom"


def test_needs_registrations() -> None:
    with pytest.raises(ValueError, match="empty"):
        AudioContainerFactory(registrations=())


def test_registrations_reject_other_types() -> None:
    with pytest.raises(UnsupportedSampleTypeError):
        NumpyContainerRegistration().build(torch.zeros((1, 4)), 8000, SampleLayout.CHANNEL_FIRST)
    with pytest.raises(UnsupportedSampleTypeError):
        TensorContainerRegistration().build(
            np.zeros((1, 4), np.float32), 8000, SampleLayout.CHANNEL_FIRST
        )
    assert not TensorContainerRegistration().matches(np.zeros((1, 4), np.float32))
    assert not NumpyContainerRegistration().matches(torch.zeros((1, 4)))


def test_matching_does_not_import_torch() -> None:
    script: str = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "from audio_container import AudioContainerFactory",
            "AudioContainerFactory().build(np.zeros((2, 8), np.float32), 8000)",
            "try:",
            "    AudioContainerFactory().build([0.0], 8000)",
            "except TypeError:",
            "    pass",
            "print('torch' in sys.modules)",
        ]
    )
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
