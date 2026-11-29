import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from ..container_registration import ContainerRegistration
from ..errors import UnsupportedSampleTypeError
from ..sample_layout import SampleLayout

if TYPE_CHECKING:
    from .container import TensorAudioContainer


@dataclass(frozen=True)
class TensorContainerRegistration(ContainerRegistration):
    """
    Registration of torch tensors, held by `TensorAudioContainer`.

    Matching never imports torch: samples can only be a tensor once torch
    has been imported.
    """

    @override
    def matches(self, samples: object) -> bool:
        if "torch" not in sys.modules:
            return False
        import torch

        return isinstance(samples, torch.Tensor)

    @override
    def build(
        self, samples: object, sample_rate: int, layout: SampleLayout
    ) -> "TensorAudioContainer":
        if "torch" in sys.modules:
            import torch

            if isinstance(samples, torch.Tensor):
                from .container import TensorAudioContainer

                return TensorAudioContainer.from_layout(samples, sample_rate, layout)
        raise UnsupportedSampleTypeError(f"Expected a torch tensor, got {type(samples).__name__}")
