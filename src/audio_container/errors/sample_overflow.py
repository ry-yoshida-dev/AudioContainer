class SampleOverflowError(ValueError):
    """
    Raised when samples outside ``[-1, 1]`` would be clipped against the conversion policy.
    """
