class IncompatibleAudioError(ValueError):
    """
    Raised when audio to be combined differs in sample rate, channel count, format or device.
    """
