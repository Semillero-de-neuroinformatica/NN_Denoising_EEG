import numpy as np
import os

from typing import Tuple, List, Dict

from src.utils.parameters import load_params
from src.utils.logger import get_logger

CONFIG = load_params("training_params.yaml")
logger = get_logger(__name__)


def load_data(
    data_path: str,
    subsets: List[str] = ["train", "test", "validation"],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Load the data from the specified path.

    Args:

    data_path: str
        The path where the data is stored.

    subsets: List[str]
        The subsets to load.

    Returns:

    Dict[str, Tuple[np.ndarray, np.ndarray]]
        The loaded data.
    """

    data = {}

    logger.info("Loading data...")

    try:
        for subset in subsets:
            clean = np.load(os.path.join(data_path, subset, "sx_clean.npy"))
            noisy = np.load(os.path.join(data_path, subset, "sx_noisy.npy"))

            data[subset] = (clean, noisy)
    except FileNotFoundError as e:
        logger.error(f"Error loading data: {str(e)}")
        raise e
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise e

    return data


def main() -> None:
    pass


if __name__ == "__main__":
    main()
