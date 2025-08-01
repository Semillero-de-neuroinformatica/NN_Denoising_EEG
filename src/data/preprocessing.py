import os
import mne
import numpy as np

from mne_bids import BIDSPath, read_raw_bids
from mne_icalabel import label_components
from src.utils.logger import get_logger

logger = get_logger(__name__)

DATATYPE = "eeg"
PREPROCESSING_PATH = "data/processed/preprocessing"

chan_locs_ext = [
    ".locs",
    ".loc",
    ".eloc",
    ".sfp",
    ".csd",
    ".elc",
    ".txt",
    ".csd",
    ".elp",
    ".bvef",
    ".xyz",
]


def find_chan_locs(root_folder: str) -> str:
    """
    Find the channel locations file in the root folder.

    Args:

    root_folder: str
        The root folder where the channel locations file will be searched.

    """

    for root, _, files in os.walk(root_folder):
        for file in files:
            if any(file.endswith(ext) for ext in chan_locs_ext):
                path_file = os.path.join(root, file)
                return path_file

    return None


def preprocessing(
    dataset_path: str,
    subject: str,
    session: str = "t1"
) -> None:
    """
    Preprocess the EEG data:
        - Load the raw data.
        - Set the montage.
        - Set the EEG reference.
        - Apply a high-pass filter at 1 Hz.
        - Apply a low-pass filter at 80 Hz.
        - Apply a notch filter at 50 Hz.
        - Detect bad channels.
        - Interpolate bad channels.
        - Apply ICA.
        - Exclude components.
        - Apply ICA to the data.
        - Export the cleaned and interpolated data.

    Args:

    dataset_path: str
        The path to the dataset.
    subject: str
        The subject to preprocess.
    session: str
        The session to preprocess.

    Returns:

    None

    """
    os.makedirs(PREPROCESSING_PATH, exist_ok=True)

    bids = BIDSPath(
        root=dataset_path,
        extension=".edf",
        datatype="eeg",
        task="resteyesc",
        subject=subject,
        session=session,
    )

    raw = read_raw_bids(bids)
    raw = mne.io.read_raw_edf(raw.filenames[0], preload=True)
    chan_locs = find_chan_locs(dataset_path)
    print(chan_locs)
    montage = mne.channels.read_custom_montage(chan_locs)

    if chan_locs is None:
        montage = mne.channels.make_dig_montage("standard_1020")

    patient_raw = raw.copy()
    patient_raw.set_montage(montage)

    patient_raw_ref = patient_raw.copy().set_eeg_reference(ref_channels="average")

    patient_ref_hp1hz = patient_raw_ref.copy().filter(
        l_freq=1, h_freq=None, method="iir", iir_params=dict(order=4, ftype="butter")
    )

    patient_hp1hz_lp80hz = patient_ref_hp1hz.copy().filter(
        l_freq=None, h_freq=80, method="iir", iir_params=dict(order=4, ftype="butter")
    )
    patient_lp80hz_notch50hz = patient_hp1hz_lp80hz.copy().notch_filter(
        freqs=50,
        trans_bandwidth=12,
        method="iir",
        iir_params=dict(order=4, ftype="butter"),
    )

    eeg_channels_data = patient_lp80hz_notch50hz.get_data()
    sd_vals = np.std(eeg_channels_data, axis=1)
    z_scores = (sd_vals - np.mean(sd_vals)) / np.std(sd_vals)
    bad_channels = np.where(z_scores > 3)[0]

    patient_notch50hz_clean = patient_lp80hz_notch50hz.copy()

    patient_notch50hz_clean.info["bads"] = [
        patient_lp80hz_notch50hz.ch_names[i] for i in bad_channels
    ]
    patient_clean_interp = patient_lp80hz_notch50hz.copy().interpolate_bads(
        reset_bads=True
    )

    n_channels = len(patient_clean_interp.ch_names)

    ica = mne.preprocessing.ICA(
        n_components=n_channels, random_state=97, max_iter=800, method="infomax"
    )
    ica.fit(patient_clean_interp)

    labels = label_components(patient_clean_interp, ica, method="iclabel")

    ica.exclude = [
        i for i, label in enumerate(labels) if label != "brain" or label != "other"
    ]
    patient_interp_ica = ica.apply(patient_clean_interp, n_pca_components=None)

    clean_interp_file = os.path.join(
        PREPROCESSING_PATH, f"sub-{subject}_clean_interp.edf"
    )
    interp_ica_file = os.path.join(
        PREPROCESSING_PATH, f"sub-{subject}_interp_ica.edf")

    patient_clean_interp.export(clean_interp_file, fmt="edf", overwrite=True)
    patient_interp_ica.export(interp_ica_file, fmt="edf", overwrite=True)


def auto_preprocessing(dataset_path: str) -> None:
    """
    Automatically preprocess the EEG data.

    Args:

    dataset_path: str
        The path to the dataset.

    Returns:

    None
    """

    list_dir: list = os.listdir(dataset_path)
    subject = []

    for dir in list_dir:
        if dir[:4] == "sub-":
            subject.append(dir[4:])

    for sub in subject:
        preprocessing(dataset_path, sub, "t1")

        if len(os.listdir(dataset_path + "/sub-" + sub)) > 1:
            preprocessing(dataset_path, sub, "t2")


def main() -> None:
    pass


if __name__ == "__main__":
    main()
