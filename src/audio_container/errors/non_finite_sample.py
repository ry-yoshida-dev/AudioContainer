class NonFiniteSampleError(ValueError):
    """
    Raised when NaN or infinite samples cannot be represented in the target format.
    """
