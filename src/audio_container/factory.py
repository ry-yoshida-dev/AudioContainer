from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, overload

from .container_registration import ContainerRegistration
from .errors import UnsupportedSampleTypeError
from .numpy import NumpyContainerRegistration
from .sample_layout import SampleLayout
from .tensor import TensorContainerRegistration

if TYPE_CHECKING:
    from .container import AudioContainer
    from .numpy.container import NumpyAudioContainer
    from .tensor.container import TensorAudioContainer
    from .types import NumpySamples, TensorSamples


def _default_registrations() -> tuple[ContainerRegistration, ...]:
    return (NumpyContainerRegistration(), TensorContainerRegistration())


@dataclass(frozen=True)
class AudioContainerFactory:
    """
    Builds the container that holds raw samples of whatever array type they are.

    Each registration links one array type to its container. The first
    registration whose `ContainerRegistration.matches` accepts the samples
    builds the container, so earlier registrations take priority. The
    default registrations hold NumPy arrays and torch tensors; torch is
    imported only when a tensor is given.

    Attributes
    ----------
    registrations : tuple[ContainerRegistration, ...]
        Registrations in priority order.
    """

    registrations: tuple[ContainerRegistration, ...] = field(default_factory=_default_registrations)

    def __post_init__(self) -> None:
        """
        Validate the registrations.

        Raises
        ------
        ValueError
            If there are no registrations.
        """
        if not self.registrations:
            raise ValueError("registrations must not be empty")

    def with_registrations(
        self, registrations: Sequence[ContainerRegistration]
    ) -> AudioContainerFactory:
        """
        Return a factory that tries more registrations before these.

        Parameters
        ----------
        registrations : Sequence[ContainerRegistration]
            Registrations to try first, in priority order.

        Returns
        -------
        AudioContainerFactory
            Factory with `registrations` followed by the current ones.
        """
        return AudioContainerFactory(registrations=(*registrations, *self.registrations))

    @overload
    def build(
        self,
        samples: NumpySamples,
        sample_rate: int,
        layout: SampleLayout = SampleLayout.CHANNEL_FIRST,
    ) -> NumpyAudioContainer: ...

    @overload
    def build(
        self,
        samples: TensorSamples,
        sample_rate: int,
        layout: SampleLayout = SampleLayout.CHANNEL_FIRST,
    ) -> TensorAudioContainer: ...

    @overload
    def build[SamplesT](
        self,
        samples: SamplesT,
        sample_rate: int,
        layout: SampleLayout = SampleLayout.CHANNEL_FIRST,
    ) -> AudioContainer[SamplesT]: ...

    def build(
        self,
        samples: object,
        sample_rate: int,
        layout: SampleLayout = SampleLayout.CHANNEL_FIRST,
    ) -> object:
        """
        Build the container that holds samples of their array type.

        Parameters
        ----------
        samples : object
            Raw samples arranged as `layout` describes.
        sample_rate : int
            Samples per second per channel.
        layout : SampleLayout, optional
            Arrangement of `samples`, by default channel-first.

        Returns
        -------
        object
            The container of the first matching registration:
            `NumpyAudioContainer` for NumPy arrays and `TensorAudioContainer`
            for torch tensors by default.

        Raises
        ------
        UnsupportedSampleTypeError
            If no registration matches the samples.
        """
        for registration in self.registrations:
            if registration.matches(samples):
                return registration.build(samples, sample_rate, layout)
        raise UnsupportedSampleTypeError(
            f"No registered container holds samples of type {type(samples).__name__}"
        )
