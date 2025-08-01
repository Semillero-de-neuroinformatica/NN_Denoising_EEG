import numpy as np

from scipy.signal import ShortTimeFFT
from scipy.signal.windows import gaussian
from src.utils.logger import get_logger

logger = get_logger(__name__)


def stfft(
    signal: np.ndarray,
    sampling_frequency: int,
    window_size: int,
    hop_size: int,
    gaussian_std: float,
) -> np.ndarray:
    """
    Apply the Short Time Fast Fourier Transform (STFFT) to a signal.

    Args:

    signal: np.ndarray
        The signal to be transformed.
    sampling_frequency: int
        The sampling frequency of the signal.
    window_size: int
        The size of the window.
    hop_size: int
        The size of the hop.
    gaussian_std: float
        The standard deviation of the Gaussian window.

    Returns:

    np.ndarray -> The transformed signal
    """

    sft = create_sft(
        sampling_frequency=sampling_frequency,
        gaussian_std=gaussian_std,
        window_size=window_size,
        hop_size=hop_size,
    )

    return sft.stft(signal)


def inverse_stfft(
    sampling_frequency: int,
    window_size: int,
    hop_size: int,
    gaussian_std: float,
    sx: np.ndarray = None,
    magnitude: np.ndarray = None,
    phase: np.ndarray = None,
) -> np.ndarray:
    """
    Inverse the Short Time Fast Fourier Transform (STFFT) to a signal.

    Args:

    sx: np.ndarray
        The transformed signal.
    sampling_frequency: int
        The sampling frequency of the signal.
    window_size: int
        The size of the window.
    hop_size: int
        The size of the hop.
    gaussian_std: float
        The standard deviation of the Gaussian window.

    Returns:

    np.ndarray -> The recovered signal.
    """

    if sx is None:
        sx = magnitude * np.exp(1j * phase)

    sft = create_sft(
        sampling_frequency=sampling_frequency,
        gaussian_std=gaussian_std,
        window_size=window_size,
        hop_size=hop_size,
    )

    return sft.istft(sx)


def create_sft(
    sampling_frequency: int,
    window_size: int,
    hop_size: int,
    gaussian_std: float,
) -> ShortTimeFFT:
    """
    Create a Short Time Fast Fourier Transform (STFFT) object.

    Args:

    sampling_frequency: int
        The sampling frequency of the signal.
    window_size: int
        The size of the window.
    hop_size: int
        The size of the hop.
    gaussian_std: float
        The standard deviation of the Gaussian window.

    Returns:

    ShortTimeFFT -> The STFFT object."""
    window = gaussian(window_size, std=gaussian_std, sym=True)
    sft = ShortTimeFFT(
        win=window,
        hop=hop_size,
        fs=sampling_frequency,
        mfft=window_size,
        scale_to="magnitude",
    )

    return sft


def get_phase(
    sx_noisy: np.ndarray,
) -> np.ndarray:
    """
    Get the phase of the spectrogram.

    Args:

    sx_noisy: np.ndarray
        The noisy signal.

    Returns:

    np.ndarray -> The phase of the spectrogram.
    """

    return np.angle(sx_noisy)


def main() -> None:
    pass


if __name__ == "__main__":
    main()
