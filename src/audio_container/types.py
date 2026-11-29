"""Sample type aliases shared by every container."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

# torch is an optional dependency; `type` aliases are evaluated lazily, so importing it only for
# type checking keeps this module importable without the torch extra.
if TYPE_CHECKING:
    import torch

type NumpySamples = NDArray[np.float32 | np.float64 | np.int16 | np.int32]
type TensorSamples = torch.Tensor
