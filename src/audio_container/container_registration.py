from abc import ABC, abstractmethod

from .sample_layout import SampleLayout


class ContainerRegistration(ABC):
    """
    Link between one raw sample type and the container that holds it.

    `AudioContainerFactory` asks each registration in turn whether it
    `matches` the samples, and lets the first match `build` the container.
    Implement this class to make the factory accept another array type.
    """

    @abstractmethod
    def matches(self, samples: object) -> bool:
        """
        Return whether this registration holds samples of this type.

        Must not import an optional dependency that is not yet loaded: if
        the library of an array type is not imported, no samples of that type
        can exist.

        Parameters
        ----------
        samples : object
            Raw samples given to the factory.

        Returns
        -------
        bool
            ``True`` if `build` accepts `samples`.
        """

    # The factory holds registrations of different sample types in one tuple, and
    # AudioContainer is invariant in its sample type, so no type short of object covers
    # every registration's container without Any.
    @abstractmethod
    def build(self, samples: object, sample_rate: int, layout: SampleLayout) -> object:
        """
        Build the container of samples this registration matches.

        Parameters
        ----------
        samples : object
            Raw samples for which `matches` returned ``True``.
        sample_rate : int
            Samples per second per channel.
        layout : SampleLayout
            Arrangement of `samples`.

        Returns
        -------
        object
            An `AudioContainer` holding the samples.

        Raises
        ------
        UnsupportedSampleTypeError
            If `samples` is not of the registered type.
        """
