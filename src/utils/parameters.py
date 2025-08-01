import yaml
from pathlib import Path


def load_params(config_name: str) -> dict:
    '''
    Load the parameters from a yaml file.

    Args:

    config_name (str) {'signal_params.yaml', 'stfft_params.yaml', 'paths.yaml'}
        The name of the configuration file.

            'signal_params.yaml' -> The parameters for the signal.
            'stfft_params.yaml' -> The parameters for the STFFT.
            'paths.yaml' -> The paths for the data.
    '''

    config_path = Path("configs") / config_name
    with open(config_path, "r") as f:
        params = yaml.safe_load(f)
    return params
