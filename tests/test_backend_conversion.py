import subprocess
import sys

import numpy as np
import pytest
import torch

import audio_container
from audio_container import (
    NumpyAudioContainer,
    SampleFormat,
    TensorAudioContainer,
)

from .conftest import stereo_ramp


@pytest.mark.parametrize("sample_format", list(SampleFormat))
def test_numpy_tensor_round_trip(sample_format: SampleFormat) -> None:
    samples = (stereo_ramp(100) * 100).astype(sample_format.numpy_dtype)
    container = NumpyAudioContainer(samples=samples, sample_rate=22050)
    tensor = container.to_tensor()
    assert isinstance(tensor, TensorAudioContainer)
    assert tensor.sample_format is sample_format
    assert tensor.sample_rate == 22050
    assert tensor.samples.device == torch.device("cpu")
    round_trip = tensor.to_numpy()
    np.testing.assert_array_equal(round_trip.samples, samples)
    assert round_trip.samples.dtype == samples.dtype
    assert round_trip.sample_rate == 22050


def test_conversions_copy() -> None:
    container = NumpyAudioContainer(samples=stereo_ramp(10), sample_rate=8000)
    tensor = container.to_tensor()
    tensor.samples[0, 0] = 5.0
    assert container.samples[0, 0] == 0.0
    array = tensor.to_numpy()
    array.samples[0, 0] = 7.0
    assert float(tensor.samples[0, 0]) == 5.0


def test_read_only_and_non_contiguous_arrays() -> None:
    samples = stereo_ramp(10).T.copy().T
    samples.flags.writeable = False
    tensor = NumpyAudioContainer(samples=samples, sample_rate=8000).to_tensor()
    np.testing.assert_array_equal(tensor.samples.numpy(), samples)


def test_tensor_with_gradient_converts_detached() -> None:
    samples = torch.zeros((1, 4), requires_grad=True)
    container = TensorAudioContainer(samples=samples, sample_rate=8000)
    np.testing.assert_array_equal(container.to_numpy().samples, np.zeros((1, 4), np.float32))


def test_to_numpy_and_to_tensor_on_own_type_return_self() -> None:
    container = NumpyAudioContainer(samples=stereo_ramp(10), sample_rate=8000)
    assert container.to_numpy() is container
    tensor = container.to_tensor()
    assert tensor.to_tensor() is tensor
    assert tensor.to_tensor(torch.device("cpu")) is tensor


def test_to_tensor_moves_device() -> None:
    tensor = NumpyAudioContainer(samples=stereo_ramp(10), sample_rate=8000).to_tensor(
        torch.device("meta")
    )
    assert tensor.samples.device.type == "meta"
    assert tensor.to_tensor(torch.device("meta")) is tensor


def test_operations_stay_on_device() -> None:
    tensor = TensorAudioContainer(samples=torch.zeros((2, 8), device="meta"), sample_rate=8000)
    assert tensor.slice_samples(1, 5).samples.device.type == "meta"
    assert tensor.downmix_to_mono().upmix_from_mono(3).samples.device.type == "meta"
    assert tensor.select_channels([1]).pad(1, 1).samples.device.type == "meta"
    assert tensor.to_sample_format(SampleFormat.FLOAT64).samples.device.type == "meta"


def test_lazy_package_attribute() -> None:
    assert audio_container.TensorAudioContainer is TensorAudioContainer
    with pytest.raises(AttributeError):
        audio_container.__getattr__("Missing")


def test_missing_extra_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def find_nothing(name: str) -> None:
        return None

    monkeypatch.setattr(audio_container.tensor, "find_spec", find_nothing)
    with pytest.raises(ModuleNotFoundError, match=r"audio-container\[torch\]"):
        NumpyAudioContainer(stereo_ramp(4), 8000).to_tensor()


def test_package_does_not_import_torch() -> None:
    script = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import audio_container",
            "container = audio_container.NumpyAudioContainer(np.zeros((2, 8), np.float32), 8000)",
            "container.downmix_to_mono().resample(4000).pad(1, 1).slice_samples(0, 2)",
            "print('torch' in sys.modules)",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
