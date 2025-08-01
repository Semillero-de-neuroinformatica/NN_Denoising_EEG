import numpy as np
from src.utils.logger import get_logger

logger = get_logger(__name__)


def normalize_spectrogram(
    data: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, dict]:
    """
    Min–Max normalize the spectrogram to the range [0, 1] and save parameters.

    Args:
        data: np.ndarray
            The spectrogram data to normalize.
        eps: float
            Small epsilon to avoid division by zero.
    Returns:
        spec_norm: np.ndarray
            The normalized spectrogram.
    """
    mn = np.min(data)
    mx = np.max(data)
    spec_norm = (data - mn) / (mx - mn + eps)
    return spec_norm


def normalize_signal(
    data: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Min–Max normalize the signal to the range [0, 1] and save parameters.

    Args:
        data: np.ndarray
            The signal data to normalize.
        eps: float
            Small epsilon to avoid division by zero.
    Returns:
        data_norm: np.ndarray
            The normalized signal.
    """
    mn = np.min(data)
    mx = np.max(data)
    data_norm = (data - mn) / (mx - mn + eps)
    return data_norm


def standardize_signal(
    data: np.ndarray,
) -> np.ndarray:
    """
    Standardize the signal to have mean 0 and variance 1.

    Args:
        data: np.ndarray
            The signal data to standardize.
        param_name: str
            Filename to save normalization parameters.
        params_dir: str
            Directory where parameters will be stored.

    Returns:
        data_std: np.ndarray
            The standardized signal.
    """
    logger.info("Standardizing signal...")
    mean = np.mean(data)
    std = np.std(data)
    data_std = (data - mean) / (std + 1e-8)

    return data_std
