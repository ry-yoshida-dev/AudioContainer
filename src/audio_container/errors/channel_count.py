class ChannelCountError(ValueError):
    """
    Raised when an operation needs a different channel count than the audio has.
    """
