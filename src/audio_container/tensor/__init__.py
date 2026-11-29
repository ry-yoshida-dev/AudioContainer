from importlib.util import find_spec
from typing import TYPE_CHECKING

from .container_registration import TensorContainerRegistration

if TYPE_CHECKING:
    from .container import TensorAudioContainer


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
    if name != "TensorAudioContainer":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if find_spec("torch") is None:
        raise ModuleNotFoundError(
            "TensorAudioContainer needs torch; "
            + "install it with `pip install 'audio-container[torch]'`"
        )
    from .container import TensorAudioContainer

    return TensorAudioContainer


__all__ = ["TensorAudioContainer", "TensorContainerRegistration"]
