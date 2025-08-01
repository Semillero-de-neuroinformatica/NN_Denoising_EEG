import argparse


def parse_preprocess_args() -> argparse.Namespace:
    '''
    Parse the arguments for the preprocess functions

    Returns:

    args: argparse.Namespace
        The parsed arguments
            'dataset_path': str -> Path to the dataset
            'subject': str -> Subject to preprocess
            'session': str -> Session to preprocess
    '''

    parser = argparse.ArgumentParser(description="Preprocess the dataset")
    parser.add_argument("dataset_path", type=str, help="Path to the dataset")
    parser.add_argument("subject", type=str, help="Subject to preprocess")
    parser.add_argument("session", type=str,
                        help="Session to preprocess",
                        default=None
                        )
    return parser.parse_args()


def parse_auto_preprocess_args() -> argparse.Namespace:
    '''
    Parse the arguments for the auto_preprocess functions

    Returns:

    args: argparse.Namespace
        The parsed arguments
            'dataset_path': str -> Path to the dataset
    '''

    parser = argparse.ArgumentParser(description="Auto preprocess the dataset")
    parser.add_argument("dataset_path", type=str, help="Path to the dataset")
    return parser.parse_args()


def parse_signals_args() -> argparse.Namespace:
    '''
    Parse the arguments for the signals functions

    Returns:

    args: argparse.Namespace
        The parsed arguments
            'len_train': int -> Length of the training set (default=10000)
            'len_test': int -> Length of the test set (default=1500)
            'len_val': int -> Length of the validation set (default=1500)
    '''

    parser = argparse.ArgumentParser(description="Generate signals")
    parser.add_argument("--len_train",
                        type=int,
                        help="Length of the training set",
                        default=700,
                        required=False
                        )
    parser.add_argument("--len_test",
                        type=int,
                        help="Length of the test set",
                        default=150,
                        required=False
                        )
    parser.add_argument("--len_val",
                        type=int,
                        help="Length of the validation set",
                        default=150,
                        required=False
                        )

    return parser.parse_args()


def main() -> None:
    pass


if __name__ == "__main__":
    main()
