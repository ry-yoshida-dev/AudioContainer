from dataclasses import dataclass
from typing import cast, override

import numpy as np

from ..container_registration import ContainerRegistration
from ..errors import UnsupportedSampleTypeError
from ..sample_layout import SampleLayout
from ..types import NumpySamples
from .container import NumpyAudioContainer


@dataclass(frozen=True)
class NumpyContainerRegistration(ContainerRegistration):
    """
    Registration of NumPy arrays, held by `NumpyAudioContainer`.
    """

    @override
    def matches(self, samples: object) -> bool:
        return isinstance(samples, np.ndarray)

    @override
    def build(self, samples: object, sample_rate: int, layout: SampleLayout) -> NumpyAudioContainer:
        if not isinstance(samples, np.ndarray):
            raise UnsupportedSampleTypeError(
                f"Expected a NumPy array, got {type(samples).__name__}"
            )
        # The container validates the data type, which the array type leaves open.
        array: NumpySamples = cast("NumpySamples", samples)
        return NumpyAudioContainer.from_layout(array, sample_rate, layout)
