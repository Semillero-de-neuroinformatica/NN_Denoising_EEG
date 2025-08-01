
from tensorflow.keras import models

from src.utils.logger import get_logger
from src.utils.metrics import CUSTOM_METRICS

logger = get_logger(__name__)


def load_model(model_path: str) -> models.Model:
    """
    Load a model from a given path.

    Args:

    model_path: str
        Path to the model.

    Returns:

    models.Model
        Model.
    """

    try:
        logger.info("Loading model...")
        model = models.load_model(
            model_path,
            custom_objects=CUSTOM_METRICS
        )
    except FileNotFoundError as e:
        logger.error(f"Error loading model: {str(e)}")
        raise e

    return model
