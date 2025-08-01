import os
import numpy as np

from typing import Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_folders(
    base_path: str,
    subfolders: list[str],
) -> None:
    """
    Create the folders for the database.

    Args:

    base_path: str
        The path where the folders will be created.
    subfolders: list[str]
        The subfolders to be created.

    Returns:

    None
    """

    if os.path.exists(base_path):
        logger.info("The base path already exists.")
        return

    logger.info("Creating folders...")
    logger.info("base path: %s", base_path)
    logger.info("subfolders: %s", subfolders)

    for subfolder in subfolders:
        path = os.path.join(base_path, subfolder)
        os.makedirs(path, exist_ok=True)


def save_data(
    base_path: str,
    data: Dict[str, np.ndarray],
) -> None:
    """
    Save the data in .npy format.

    Args:

    base_path: str
        The path where the data will be saved.

    data: np.ndarray
        The data to be saved.

    file_name: str
        The name of the file.

    Returns:
    None
    """

    logger.info("Saving data...")
    logger.info("base path: %s", base_path)

    for key, value in data.items():
        file_path = os.path.join(base_path, f"{key}.npy")
        np.save(file_path, value)


def main() -> None:
    pass


if __name__ == "__main__":
    main()
