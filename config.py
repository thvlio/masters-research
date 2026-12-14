from pathlib import Path


class Config:

    # paths

    DATA_DIR = Path('data')

    IMAGES_DIR = Path('images')

    CRSIDLAB_DIR = Path('crsidlab') / 'CRSIDLab_3_0_Sept2024_Corrigida'

    CSV_DIR = DATA_DIR / 'csvs'

    RECORDS_DIR = DATA_DIR / 'selected'

    PPG_DIR = DATA_DIR / 'ppg'

    ECG_ABP_DIR = DATA_DIR / 'ecg+abp'

    PYPPG_DIR = DATA_DIR / 'pyppg'

    EDR_DIR = DATA_DIR / 'edr'

    PYPPG_TEMP_DIR = PYPPG_DIR / 'temp'

    SUBJECTS_PATH = CSV_DIR / 'subjects.csv'

    SAMPLES_PATH = CSV_DIR / 'samples.csv'

    POINTS_PATH = CSV_DIR / 'points.csv'

    WAVEFORMS_PATH = CSV_DIR / 'waveforms.csv'

    FEATURES_PATH = CSV_DIR / 'features.csv'

    # signals

    SIGNAL_NAMES = ['II', 'PLETH', 'ABP']

    SIGNAL_FS = 125

    # processing

    NUM_SELECTED_CYCLES = 30

    NUM_DISCARDED_EDGE_CYCLES = 2

    # training
