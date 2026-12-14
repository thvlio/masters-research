import subprocess
from pathlib import Path
from typing import Any, Literal

import matlab
import matlab.engine
import numpy as np
import pandas as pd
import scipy.io
import scipy.signal
import wfdb.io

from config import Config as c


def load_samples(
            samples_path: str | Path = c.SAMPLES_PATH
        ) -> pd.DataFrame:
    return pd.read_csv(samples_path, index_col='subject_id')


def load_waveforms(
            waveforms_path: str | Path = c.WAVEFORMS_PATH
        ) -> pd.DataFrame:
    return pd.read_csv(waveforms_path, parse_dates=['record_start'])


def load_mimic_resp(
            record_name: Path,
            sample_start: int | None = None,
            sample_end: int | None = None
        ) -> tuple[np.ndarray, np.ndarray]:

    signals, fields = wfdb.io.rdsamp(record_name, sampfrom=sample_start, sampto=sample_end, channel_names=['RESP'])

    resp_time = np.arange(0, fields['sig_len'] / fields['fs'], 1 / fields['fs'])
    resp_data = signals.squeeze()

    return resp_time, resp_data


def load_patient_data(
            patient_file: str,
            data_dir: Path = c.CRSIDLAB_DIR / 'subjects'
        ) -> dict[str, Any]:
    data_path = data_dir / patient_file
    return scipy.io.loadmat(data_path)


def save_updated_patient_data(
            original_data: dict[str, np.ndarray | int | float],
            edr_data: np.ndarray,
            patient_file: str,
            data_dir: Path = c.EDR_DIR / 'subjects'
        ) -> None:
    data_path = data_dir / patient_file
    updated_data = {k: v for k, v in original_data.items() if not k.startswith('_')} | {'edr': edr_data}
    scipy.io.savemat(data_path, updated_data)


def load_rri_processed_data(
            patient_file: str,
            ecg_abp_dir: Path = c.ECG_ABP_DIR
        ) -> tuple[np.ndarray, np.ndarray, int | float]:

    mat_dict = scipy.io.loadmat(ecg_abp_dir / patient_file)

    ecg = mat_dict['ecg_data']
    peaks = mat_dict['rri_index']
    fs = mat_dict['ecg_fs'].item()

    return ecg, peaks, fs


def make_filter(
            design: str = 'butter',
            wn: int | tuple[int, int] = (0.1, 10),
            btype: str = 'band',
            *,
            fs: int = c.SIGNAL_FS
        ) -> np.ndarray:

    if design == 'cheby2':
        filt = scipy.signal.cheby2(4, 20, wn, btype=btype, fs=fs, output='sos')
    elif design == 'butter':
        filt = scipy.signal.butter(4, wn, btype=btype, fs=fs, output='sos')
    elif design == 'bessel':
        filt = scipy.signal.bessel(4, wn, btype=btype, fs=fs, output='sos')
    else:
        raise NotImplementedError

    return filt


def filter_signal(
            signal: np.ndarray,
            filt: np.ndarray
        ) -> np.ndarray:
    return scipy.signal.sosfiltfilt(filt, signal)


def interp_berger(
            time: np.ndarray,
            signal: np.ndarray,
            time_resampled: np.ndarray
        ) -> np.ndarray:

    fs = 1.0 / (time_resampled[1] - time_resampled[0])
    window_time = 2.0 * (1.0 / fs)

    time_ext = np.concatenate(([time_resampled[0] - 1 / fs], time_resampled, [time_resampled[-1] + 1 / fs]))
    signal_ext = np.zeros(len(time_ext))

    for i in range(1, len(time_ext) - 1):

        left_edge = np.searchsorted(time, time_ext[i - 1], side='left')
        right_edge = np.searchsorted(time, time_ext[i + 1], side='left')

        if left_edge == right_edge:
            signal_ext[i] = window_time * signal[left_edge]

        else:

            a = time[left_edge] - time_ext[i - 1]
            signal_ext[i] = a * signal[left_edge]

            if (right_edge - left_edge) > 1:
                prev = left_edge
                for j in range(1, right_edge - left_edge):
                    current = left_edge + j
                    a = time[current] - time[prev]
                    signal_ext[i] += a * signal[current]
                    prev = current
            else:
                j = 0

            a = time_ext[i + 1] - time[left_edge + j]
            signal_ext[i] += a * signal[right_edge]

    signal_resampled = signal_ext[1:-1] / window_time
    return signal_resampled


def resample_signal(
            time: np.ndarray,
            signal: np.ndarray,
            time_resampled: np.ndarray,
            method: str = 'linear'
        ) -> np.ndarray:

    if method == 'linear':
        signal_resampled = np.interp(time_resampled, time, signal)
    elif method == 'berger':
        signal_resampled = interp_berger(time, signal, time_resampled)
    else:
        raise NotImplementedError

    return signal_resampled


def standardize_signal(
            signal: np.ndarray
        ) -> np.ndarray:
    return (signal - signal.mean()) / signal.std()


def start_matlab_engine(
            crsidlab_dir: Path = c.CRSIDLAB_DIR
        ) -> matlab.engine.MatlabEngine:

    eng = matlab.engine.start_matlab()
    eng.cd(crsidlab_dir.as_posix(), nargout=0)

    return eng


def calc_edr_matlab(
            ecg: np.ndarray,
            peaks: np.ndarray,
            fs: int | float,
            eng: matlab.engine.MatlabEngine
        ) -> tuple[np.ndarray, np.ndarray]:

    edr = eng.z_edr(0, matlab.double(ecg.tolist()), matlab.double((peaks / fs).tolist()), matlab.double(fs))

    edr_time = np.array([x for x, _ in edr])
    edr_data = np.array([y for _, y in edr])
    return edr_time, edr_data


def calc_edr_c(
            ecg: np.ndarray,
            peaks: np.ndarray,
            fs: int | float,
            dt_1: float = 0.04,
            dt_2: float = 0.04,
            tmp_dir: str | Path = c.EDR_DIR / 'tmp'
        ) -> tuple[np.ndarray, np.ndarray]:

    edr_record_name = 'c_tmp'

    wfdb.io.wrsamp(edr_record_name, fs=fs, units=['mV'], sig_name=['II'], p_signal=ecg, write_dir=tmp_dir)

    sample = peaks.squeeze()
    symbol = ['N'] * len(sample)
    wfdb.io.wrann(edr_record_name, 'atr', sample, symbol=symbol, fs=fs, write_dir=tmp_dir)

    subprocess.run(['edr', '-r', tmp_dir / edr_record_name, '-i', 'atr', '-d', str(dt_1), str(dt_2)], check=True)

    annot = wfdb.io.rdann((tmp_dir / edr_record_name).as_posix(), 'edr')
    edr_time = annot.sample / fs
    edr_data = annot.num

    return edr_time, edr_data


def calc_edr(
            ecg: np.ndarray,
            peaks: np.ndarray,
            fs: int | float,
            impl: str = 'c',
            **kwargs
            # *,
            # dt_1: float = 0.04,
            # dt_2: float = 0.04,
            # tmp_dir: str | Path = c.EDR_DIR / 'tmp',
            # eng: matlab.engine.MatlabEngine | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
    if impl == 'c':
        edr_time, edr_data = calc_edr_c(ecg, peaks, fs, **kwargs)
    elif impl == 'matlab':
        edr_time, edr_data = calc_edr_matlab(ecg, peaks, fs, **kwargs)
    else:
        raise NotImplementedError
    return edr_time, edr_data
