"""In-memory waveform containers over NumPy arrays and torch tensors."""

from importlib.util import find_spec
from typing import TYPE_CHECKING

from .container import AudioContainer
from .container_registration import ContainerRegistration
from .errors import (
    AudioShapeError,
    ChannelCountError,
    ChannelIndexError,
    IncompatibleAudioError,
    NonFiniteSampleError,
    SampleOverflowError,
    SampleRangeError,
    UnsupportedSampleFormatError,
    UnsupportedSampleTypeError,
)
from .factory import AudioContainerFactory
from .numpy import NumpyAudioContainer, NumpyContainerRegistration
from .padding_mode import PaddingMode
from .resampling import BoundaryExtension, PolyphaseResampler, Window, WindowFunction
from .sample_conversion import IntegerScaling, OutOfRangePolicy, SampleConversionOptions
from .sample_format import SampleFormat
from .sample_layout import SampleLayout
from .tensor import TensorContainerRegistration
from .time_rounding import TimeRounding
from .types import NumpySamples, TensorSamples

if TYPE_CHECKING:
    from .tensor import TensorAudioContainer


def __getattr__(name: str) -> object:
    """
    Import `TensorAudioContainer` on first access, as it needs the torch extra.

    Parameters
    ----------
    name : str
        Attribute looked up on the package.

    Returns
    -------
    object
        The container class.

    Raises
    ------
    ModuleNotFoundError
        If torch is not installed.
    AttributeError
        If the package has no such attribute.
    """
    if name == "TensorAudioContainer":
        from .tensor import TensorAudioContainer

        return TensorAudioContainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AudioContainer",
    "AudioContainerFactory",
    "AudioShapeError",
    "BoundaryExtension",
    "ChannelCountError",
    "ChannelIndexError",
    "ContainerRegistration",
    "IncompatibleAudioError",
    "IntegerScaling",
    "NonFiniteSampleError",
    "NumpyAudioContainer",
    "NumpyContainerRegistration",
    "NumpySamples",
    "OutOfRangePolicy",
    "PaddingMode",
    "PolyphaseResampler",
    "SampleConversionOptions",
    "SampleFormat",
    "SampleLayout",
    "SampleOverflowError",
    "SampleRangeError",
    "TensorContainerRegistration",
    "TensorSamples",
    "TimeRounding",
    "UnsupportedSampleFormatError",
    "UnsupportedSampleTypeError",
    "Window",
    "WindowFunction",
]
# A star import resolves every name in `__all__`, so the lazy container is listed only when
# torch can be imported.
if find_spec("torch") is not None:
    __all__ += ["TensorAudioContainer"]
