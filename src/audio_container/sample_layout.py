from enum import Enum


class SampleLayout(Enum):
    """
    Arrangement of channels and samples in a raw array or tensor.

    Containers always store `CHANNEL_FIRST`; the other layouts exist only at
    the boundary, when samples enter or leave a container.

    Attributes
    ----------
    CHANNEL_FIRST : str
        2-D, shape ``(channels, samples)``.
    CHANNEL_LAST : str
        2-D, shape ``(samples, channels)``, as interleaved audio and most
        file libraries use.
    MONO : str
        1-D, shape ``(samples,)``, holding a single channel.
    """

    CHANNEL_FIRST = "channel_first"
    CHANNEL_LAST = "channel_last"
    MONO = "mono"

    @property
    def dimension_count(self) -> int:
        """
        Return the number of dimensions of samples in this layout.

        Returns
        -------
        int
            1 for `MONO`, 2 otherwise.
        """
        return 1 if self is SampleLayout.MONO else 2
