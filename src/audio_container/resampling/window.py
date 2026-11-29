import math
from dataclasses import dataclass

from .window_function import WindowFunction


@dataclass(frozen=True)
class Window:
    """
    Window function with its parameter, if it takes one.

    Attributes
    ----------
    function : WindowFunction
        Shape of the window.
    parameter : float | None
        Value of `WindowFunction.parameter_name`; ``None`` for windows that
        take no parameter.
    """

    function: WindowFunction
    parameter: float | None = None

    def __post_init__(self) -> None:
        """
        Validate that the parameter matches the function.

        Raises
        ------
        ValueError
            If the function needs a parameter and none is given, takes none
            and one is given, or the parameter is not finite.
        """
        parameter_name: str | None = self.function.parameter_name
        if parameter_name is None:
            if self.parameter is not None:
                raise ValueError(f"The {self.function.name} window takes no parameter")
            return
        if self.parameter is None:
            raise ValueError(f"The {self.function.name} window needs {parameter_name}")
        if not math.isfinite(self.parameter):
            raise ValueError(f"{parameter_name} must be finite, got {self.parameter}")

    def to_scipy(self) -> str | tuple[str, float]:
        """
        Return the window in the form `scipy.signal.get_window` accepts.

        Returns
        -------
        str | tuple[str, float]
            The window name, paired with the parameter if there is one.
        """
        if self.parameter is None:
            return self.function.value
        return (self.function.value, self.parameter)
