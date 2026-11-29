import subprocess
import sys
from typing import cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import audio_container
from audio_container import (
    NumpyAudioContainer,
    NumpySamples,
    SampleFormat,
    TensorAudioContainer,
)

from .conftest import stereo_ramp


@pytest.mark.parametrize("sample_format", list(SampleFormat))
def test_numpy_tensor_round_trip(sample_format: SampleFormat) -> None:
    samples: NumpySamples = (stereo_ramp(100) * 100).astype(sample_format.numpy_dtype)
    container: NumpyAudioContainer = NumpyAudioContainer(samples=samples, sample_rate=22050)
    tensor: TensorAudioContainer = container.to_tensor()
    assert isinstance(tensor, TensorAudioContainer)
    assert tensor.sample_format is sample_format
    assert tensor.sample_rate == 22050
    assert tensor.samples.device == torch.device("cpu")
    round_trip: NumpyAudioContainer = tensor.to_numpy()
    np.testing.assert_array_equal(round_trip.samples, samples)
    assert round_trip.samples.dtype == samples.dtype
    assert round_trip.sample_rate == 22050


def test_conversions_copy() -> None:
    container: NumpyAudioContainer = NumpyAudioContainer(samples=stereo_ramp(10), sample_rate=8000)
    tensor: TensorAudioContainer = container.to_tensor()
    tensor.samples[0, 0] = 5.0
    assert container.samples[0, 0] == 0.0
    array: NumpyAudioContainer = tensor.to_numpy()
    array.samples[0, 0] = 7.0
    assert float(tensor.samples[0, 0]) == 5.0


def test_read_only_and_non_contiguous_arrays() -> None:
    samples: NDArray[np.float32] = stereo_ramp(10).T.copy().T
    samples.flags.writeable = False
    tensor: TensorAudioContainer = NumpyAudioContainer(
        samples=samples, sample_rate=8000
    ).to_tensor()
    np.testing.assert_array_equal(tensor.samples.numpy(), samples)


@pytest.mark.parametrize("layout_slice", ["time", "channel"])
def test_negative_strides(layout_slice: str) -> None:
    ramp: NDArray[np.float32] = stereo_ramp(10)
    samples: NDArray[np.float32] = ramp[:, ::-1] if layout_slice == "time" else ramp[::-1]
    tensor: TensorAudioContainer = NumpyAudioContainer(
        samples=samples, sample_rate=8000
    ).to_tensor()
    np.testing.assert_array_equal(tensor.samples.numpy(), samples)


def test_tensor_with_gradient_converts_detached() -> None:
    samples: torch.Tensor = torch.zeros((1, 4), requires_grad=True)
    container: TensorAudioContainer = TensorAudioContainer(samples=samples, sample_rate=8000)
    np.testing.assert_array_equal(container.to_numpy().samples, np.zeros((1, 4), np.float32))


def test_to_numpy_and_to_tensor_on_own_type_return_self() -> None:
    container: NumpyAudioContainer = NumpyAudioContainer(samples=stereo_ramp(10), sample_rate=8000)
    assert container.to_numpy() is container
    tensor: TensorAudioContainer = container.to_tensor()
    assert tensor.to_tensor() is tensor
    assert tensor.to_tensor(torch.device("cpu")) is tensor
    # torch also takes device strings, which `Tensor.to` resolves to the same device.
    assert tensor.to_tensor(cast("torch.device", "cpu")) is tensor


def test_to_tensor_moves_device() -> None:
    tensor: TensorAudioContainer = NumpyAudioContainer(
        samples=stereo_ramp(10), sample_rate=8000
    ).to_tensor(torch.device("meta"))
    assert tensor.samples.device.type == "meta"
    assert tensor.to_tensor(torch.device("meta")) is tensor


def test_operations_stay_on_device() -> None:
    tensor: TensorAudioContainer = TensorAudioContainer(
        samples=torch.zeros((2, 8), device="meta"), sample_rate=8000
    )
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


def test_star_import_without_extra() -> None:
    script: str = "\n".join(
        [
            "import importlib.util",
            "original_find_spec = importlib.util.find_spec",
            "importlib.util.find_spec = lambda name, package=None: (",
            "    None if name == 'torch' else original_find_spec(name, package)",
            ")",
            "from audio_container import *",
            "from audio_container.tensor import *",
            "print('TensorAudioContainer' in globals())",
        ]
    )
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_star_import_with_extra() -> None:
    namespace: dict[str, object] = {}
    exec("from audio_container import *", namespace)
    assert namespace["TensorAudioContainer"] is TensorAudioContainer


def test_package_does_not_import_torch() -> None:
    script: str = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import audio_container",
            "container = audio_container.NumpyAudioContainer(np.zeros((2, 8), np.float32), 8000)",
            "container.downmix_to_mono().resample(4000).pad(1, 1).slice_samples(0, 2)",
            "print('torch' in sys.modules)",
        ]
    )
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
