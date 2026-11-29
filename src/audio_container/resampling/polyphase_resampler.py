import math
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

from ..errors import UnsupportedSampleFormatError
from ..types import NumpySamples
from .boundary_extension import BoundaryExtension
from .window import Window
from .window_function import WindowFunction

type _ScipyPaddingType = Literal[
    "constant",
    "line",
    "mean",
    "median",
    "maximum",
    "minimum",
    "symmetric",
    "reflect",
    "edge",
    "wrap",
]


@dataclass(frozen=True, eq=False)
class PolyphaseResampler:
    """
    Polyphase resampling settings and the resampling they configure.

    Upsamples by an integer factor, applies a zero-phase FIR low-pass filter
    and downsamples by another integer factor (`scipy.signal.resample_poly`).
    The defaults match SciPy's: a Kaiser window with beta 5 and silence
    beyond both ends.

    Attributes
    ----------
    window : Window | NDArray[np.float64]
        Window from which the low-pass filter is designed, or the FIR filter
        coefficients themselves. Coefficients are applied at the upsampled
        rate, so they must be designed for the reduced up factor of the
        conversion; prefer an odd, symmetric filter to keep zero phase.
    boundary_extension : BoundaryExtension
        Values assumed beyond each end of the samples.
    constant_value : float
        Value assumed beyond the ends under `BoundaryExtension.CONSTANT`.
    """

    window: Window | NDArray[np.float64] = field(
        default_factory=lambda: Window(WindowFunction.KAISER, 5.0)
    )
    boundary_extension: BoundaryExtension = BoundaryExtension.CONSTANT
    constant_value: float = 0.0

    def __post_init__(self) -> None:
        """
        Validate the settings.

        Raises
        ------
        ValueError
            If filter coefficients are not a non-empty finite 1-D array,
            `constant_value` is not finite, or a non-zero `constant_value` is
            given with another boundary extension.
        """
        if isinstance(self.window, np.ndarray):
            if self.window.ndim != 1 or self.window.size == 0:
                raise ValueError(
                    "Filter coefficients must be a non-empty 1-D array, got shape "
                    + f"{self.window.shape}"
                )
            if not np.isfinite(self.window).all():
                raise ValueError("Filter coefficients must be finite")
        if not math.isfinite(self.constant_value):
            raise ValueError(f"constant_value must be finite, got {self.constant_value}")
        if self.constant_value != 0.0 and self.boundary_extension is not BoundaryExtension.CONSTANT:
            raise ValueError(
                "constant_value applies only to BoundaryExtension.CONSTANT, "
                + f"got {self.boundary_extension.name}"
            )

    def resample(self, samples: NumpySamples, up: int, down: int) -> NumpySamples:
        """
        Resample channel-first samples by a rational factor.

        Parameters
        ----------
        samples : NumpySamples
            Floating-point samples of shape ``(channels, samples)``.
        up : int
            Upsampling factor, coprime with `down`.
        down : int
            Downsampling factor.

        Returns
        -------
        NumpySamples
            ``ceil(samples * up / down)`` samples per channel in the data type
            of `samples`.

        Raises
        ------
        ValueError
            If `up` or `down` is not positive.
        UnsupportedSampleFormatError
            If the samples are not floating point.
        """
        if up < 1 or down < 1:
            raise ValueError(f"up and down must be at least 1, got {up} and {down}")
        match samples.dtype:
            case np.float32:
                return self._filter(samples.astype(np.float32, copy=False), up, down)
            case np.float64:
                return self._filter(samples.astype(np.float64, copy=False), up, down)
            case _:
                raise UnsupportedSampleFormatError(
                    f"Resampling needs floating-point samples, got {samples.dtype}"
                )

    def _filter[FloatT: (np.float32, np.float64)](
        self, samples: NDArray[FloatT], up: int, down: int
    ) -> NDArray[FloatT]:
        window: NDArray[np.float64] | str | tuple[str, float] = (
            self.window if isinstance(self.window, np.ndarray) else self.window.to_scipy()
        )
        filtered: NDArray[np.float32 | np.float64] = resample_poly(
            samples,
            up,
            down,
            axis=1,
            window=window,
            # scipy-stubs lags the runtime, which also takes smooth, antisymmetric, antireflect.
            padtype=cast("_ScipyPaddingType", self.boundary_extension.value),
            # SciPy rejects a constant for every other extension.
            cval=(
                self.constant_value
                if self.boundary_extension is BoundaryExtension.CONSTANT
                else None
            ),
        )
        # SciPy promotes the result to the data type of the filter coefficients.
        return filtered.astype(samples.dtype, copy=False)
