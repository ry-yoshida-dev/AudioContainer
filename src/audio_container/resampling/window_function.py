from enum import Enum


class WindowFunction(Enum):
    """
    Window that shapes the low-pass filter of polyphase resampling.

    Values are the names `scipy.signal.get_window` uses. Some functions need
    a parameter, named by `parameter_name`.

    Attributes
    ----------
    BOXCAR : str
        Rectangular window.
    TRIANGULAR : str
        Triangular window.
    BARTLETT : str
        Bartlett window, triangular with zero end points.
    HANN : str
        Hann window.
    HAMMING : str
        Hamming window.
    BLACKMAN : str
        Blackman window.
    BLACKMAN_HARRIS : str
        Minimum 4-term Blackman-Harris window.
    NUTTALL : str
        Nuttall window.
    FLAT_TOP : str
        Flat top window.
    COSINE : str
        Cosine (sine) window.
    KAISER : str
        Kaiser window; parameter ``beta`` trades main-lobe width for
        side-lobe attenuation.
    GAUSSIAN : str
        Gaussian window; parameter ``standard_deviation`` in samples.
    TUKEY : str
        Tukey window; parameter ``alpha`` is the tapered fraction.
    DPSS : str
        Discrete prolate spheroidal sequence; parameter
        ``time_half_bandwidth`` (NW).
    CHEBYSHEV : str
        Dolph-Chebyshev window; parameter ``attenuation_db`` of the side lobes.
    """

    BOXCAR = "boxcar"
    TRIANGULAR = "triang"
    BARTLETT = "bartlett"
    HANN = "hann"
    HAMMING = "hamming"
    BLACKMAN = "blackman"
    BLACKMAN_HARRIS = "blackmanharris"
    NUTTALL = "nuttall"
    FLAT_TOP = "flattop"
    COSINE = "cosine"
    KAISER = "kaiser"
    GAUSSIAN = "gaussian"
    TUKEY = "tukey"
    DPSS = "dpss"
    CHEBYSHEV = "chebwin"

    @property
    def parameter_name(self) -> str | None:
        """
        Return the name of the parameter the window needs.

        Returns
        -------
        str | None
            Name of the parameter, or ``None`` if the window takes none.
        """
        match self:
            case WindowFunction.KAISER:
                return "beta"
            case WindowFunction.GAUSSIAN:
                return "standard_deviation"
            case WindowFunction.TUKEY:
                return "alpha"
            case WindowFunction.DPSS:
                return "time_half_bandwidth"
            case WindowFunction.CHEBYSHEV:
                return "attenuation_db"
            case _:
                return None
