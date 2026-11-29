from enum import Enum


class PaddingMode(Enum):
    """
    Values `AudioContainer.pad` adds beyond each end of the samples.

    Examples show samples ``a b c d`` padded by three on each side. Every
    mode except `CONSTANT` repeats as often as the padding needs, even past
    the length of the audio.

    Attributes
    ----------
    CONSTANT : str
        A constant value: ``k k k | a b c d | k k k``.
    EDGE : str
        The first or last sample: ``a a a | a b c d | d d d``.
    REFLECT : str
        A mirror image that excludes the edge sample:
        ``d c b | a b c d | c b a``.
    SYMMETRIC : str
        A mirror image that includes the edge sample:
        ``c b a | a b c d | d c b``.
    WRAP : str
        The opposite end, as if the audio looped: ``b c d | a b c d | a b c``.
    """

    CONSTANT = "constant"
    EDGE = "edge"
    REFLECT = "reflect"
    SYMMETRIC = "symmetric"
    WRAP = "wrap"
