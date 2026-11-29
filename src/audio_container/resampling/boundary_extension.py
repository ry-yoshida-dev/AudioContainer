from enum import Enum


class BoundaryExtension(Enum):
    """
    Values the resampling filter assumes beyond each end of the samples.

    The choice affects only the first and last few samples, where the filter
    overlaps the boundary. Values are the names `scipy.signal.resample_poly`
    uses.

    Attributes
    ----------
    CONSTANT : str
        A constant value, zero unless configured otherwise.
    LINE : str
        The linear trend through the first and last samples.
    MEAN : str
        The mean of the samples.
    MEDIAN : str
        The median of the samples.
    MAXIMUM : str
        The maximum of the samples.
    MINIMUM : str
        The minimum of the samples.
    EDGE : str
        The first or last sample.
    REFLECT : str
        A mirror image that excludes the edge sample.
    SYMMETRIC : str
        A mirror image that includes the edge sample.
    WRAP : str
        The opposite end, as if the audio looped.
    SMOOTH : str
        A straight line continuing the slope of the first or last two samples.
    ANTISYMMETRIC : str
        A negated mirror image that includes the edge sample.
    ANTIREFLECT : str
        A point reflection through the edge sample.
    """

    CONSTANT = "constant"
    LINE = "line"
    MEAN = "mean"
    MEDIAN = "median"
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    EDGE = "edge"
    REFLECT = "reflect"
    SYMMETRIC = "symmetric"
    WRAP = "wrap"
    SMOOTH = "smooth"
    ANTISYMMETRIC = "antisymmetric"
    ANTIREFLECT = "antireflect"
