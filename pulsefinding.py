# Pulse-finding utilities for PHYS129L
"""
Utilities to parse PMT waveforms, measure baseline and RMS, and find
single-photoelectron (SPE) pulses using threshold and gradient methods.

Public functions:
 - _to_array(wf): robustly convert stored waveform to numpy array
 - GetBaselineAndRMS(wf, tickstart=0, tickend=20)
 - FindSPEThreshold(wf, base, rms, threshold_sigma=5.0, deadtime=10, bufferL=75, bufferR=74)
 - FindSPEGradient(wf, base, rms, gradient_window=3, gradient_thresh=5.0, deadtime=10, bufferL=75, bufferR=74)
 - FindSPE(...) alias to threshold finder
 - GetSPE(wf, finder='threshold', DEBUG=False, **kwargs)

The file is intended to be imported by the notebook and by `deconv.py`.
"""
from typing import List, Tuple
import numpy as np

# Tunable constants
BASELINE_TICKS = 20
BASELINEDEFAULT = 2050
BASETOLERANCE = 5
RMSCUT = 2.0
DEFAULT_THRESHOLD_SIGMA = 3.5
DEFAULT_GRADIENT_WINDOW = 3
DEFAULT_DEADTIME = 2
DEFAULT_DEADTIME_DELAY = 0
DEFAULT_SPE_BUFFER_L = 75
DEFAULT_SPE_BUFFER_R = 74


def _to_array(wf):
    """Convert waveform input to 1D numpy array.
    Accepts numpy arrays, lists, or comma/space separated strings.
    """
    if wf is None:
        return np.array([])
    if isinstance(wf, np.ndarray):
        return wf.astype(float)
    if isinstance(wf, list) or isinstance(wf, tuple):
        return np.asarray(wf, dtype=float)
    # assume it's a string like "[2048, 2050, ...]" or "2048,2050,..."
    s = str(wf).strip()
    # remove enclosing brackets if present
    if s.startswith('[') and s.endswith(']'):
        s = s[1:-1]
    # use numpy.fromstring which handles comma or space separated numbers
    try:
        arr = np.fromstring(s, sep=',')
        if arr.size == 0:
            # try whitespace separator
            arr = np.fromstring(s, sep=' ')
        return arr.astype(float)
    except Exception:
        return np.array([])


def GetBaselineAndRMS(wf, tickstart=0, tickend=BASELINE_TICKS) -> Tuple[float, float]:
    """Compute baseline (mean) and RMS noise using first ticks [tickstart:tickend].
    If waveform is too short, fall back to DEFAULT baseline.
    """
    wf = _to_array(wf)
    if wf.size <= tickstart:
        return float(BASELINEDEFAULT), 0.0
    tickend = min(tickend, wf.size)
    seg = wf[tickstart:tickend]
    if seg.size == 0:
        return float(BASELINEDEFAULT), 0.0
    base = float(np.mean(seg))
    rms = float(np.sqrt(np.mean((seg - base) ** 2)))
    return base, rms


def _local_maximum_index(wf, idx, window_left=1, window_right=1):
    L = max(0, idx - window_left)
    R = min(len(wf) - 1, idx + window_right)
    segment = wf[L:R + 1]
    # return relative index of local max within segment
    rel = int(np.argmax(segment))
    return L + rel


def CheckDeadTime(last_tick, candidate_tick, deadtime, deadtimedelay=0):
    if last_tick is None:
        return False
    return (candidate_tick - last_tick) <= deadtime and (candidate_tick - last_tick) > deadtimedelay


def SaveSPE(wf, spe_tick, bufferL=DEFAULT_SPE_BUFFER_L, bufferR=DEFAULT_SPE_BUFFER_R):
    wf = _to_array(wf)
    if wf.size == 0:
        return None
    start = int(spe_tick) - bufferL
    end = int(spe_tick) + bufferR + 1
    # pad if necessary
    if start < 0 or end > wf.size:
        pad_left = max(0, -start)
        pad_right = max(0, end - wf.size)
        seg = wf[max(0, start):min(wf.size, end)]
        seg = np.pad(seg, (pad_left, pad_right), mode='constant', constant_values=0)
    else:
        seg = wf[start:end]
    return seg.astype(float)


def FindSPEThreshold(
    wf,
    base,
    rms,
    threshold_sigma: float = DEFAULT_THRESHOLD_SIGMA,
    deadtime: int = DEFAULT_DEADTIME,
    deadtimedelay: int = DEFAULT_DEADTIME_DELAY,
    bufferL: int = DEFAULT_SPE_BUFFER_L,
    bufferR: int = DEFAULT_SPE_BUFFER_R,
):
    wf = _to_array(wf)
    if wf.size == 0:
        return [], [], []
    threshold = base + threshold_sigma * max(rms, 1e-9)
    candidate_ticks = []
    candidate_ampls = []
    candidate_wfs = []
    last_tick = None
    # Find indices where sample is local maximum and above threshold
    for i in range(1, wf.size - 1):
        if wf[i] > threshold and wf[i] > wf[i - 1] and wf[i] >= wf[i + 1]:
            if last_tick is not None and CheckDeadTime(last_tick, i, deadtime, deadtimedelay):
                continue
            # record
            seg = SaveSPE(wf, i, bufferL=bufferL, bufferR=bufferR)
            candidate_ticks.append(i)
            candidate_ampls.append(float(wf[i] - base))
            candidate_wfs.append(seg)
            last_tick = i
    return candidate_ampls, candidate_ticks, candidate_wfs


def FindSPEGradient(
    wf,
    base,
    rms,
    gradient_window: int = DEFAULT_GRADIENT_WINDOW,
    gradient_thresh: float = DEFAULT_THRESHOLD_SIGMA,
    deadtime: int = DEFAULT_DEADTIME,
    bufferL: int = DEFAULT_SPE_BUFFER_L,
    bufferR: int = DEFAULT_SPE_BUFFER_R,
):
    wf = _to_array(wf)
    if wf.size <= gradient_window:
        return [], [], []
    candidate_ticks = []
    candidate_ampls = []
    candidate_wfs = []
    last_tick = None
    # detect large upward gradient
    for i in range(0, wf.size - gradient_window):
        g = float(wf[i + gradient_window] - wf[i])
        if g > gradient_thresh * max(rms, 1e-9):
            # find local maximum after i
            peak = _local_maximum_index(wf, i + gradient_window, window_left=0, window_right=gradient_window)
            if last_tick is not None and CheckDeadTime(last_tick, peak, deadtime):
                continue
            seg = SaveSPE(wf, peak, bufferL=bufferL, bufferR=bufferR)
            candidate_ticks.append(peak)
            candidate_ampls.append(float(wf[peak] - base))
            candidate_wfs.append(seg)
            last_tick = peak
    return candidate_ampls, candidate_ticks, candidate_wfs


def FindSPE(*args, **kwargs):
    # default to threshold finder for backward compatibility
    return FindSPEThreshold(*args, **kwargs)


def AddBaselineRMSColumns(df, waveform_columns=('wf_00', 'wf_01', 'wf_02')):
    """Add baseline and rms columns for each waveform column in a pandas DataFrame."""
    try:
        import pandas as _pd
    except Exception:
        raise RuntimeError('pandas is required for AddBaselineRMSColumns')
    for col in waveform_columns:
        bases = []
        rmss = []
        for v in df[col].values:
            b, r = GetBaselineAndRMS(v)
            bases.append(b)
            rmss.append(r)
        df[col + '_base'] = bases
        df[col + '_rms'] = rmss
    return df


def GetSPE(wf, finder='threshold', DEBUG=False, **kwargs):
    """Main entry used by notebook. Returns:
    base, rms, spectr(None), ampls, ticks, spe_wf_v
    """
    wf = _to_array(wf)
    base, rms = GetBaselineAndRMS(wf)
    if rms < 1e-9:
        rms = 0.0
    # quality checks
    if abs(base - BASELINEDEFAULT) > BASETOLERANCE and abs(base - BASELINEDEFAULT) > 10 * rms and rms < RMSCUT:
        pass
    # choose finder
    if finder == 'gradient':
        ampls, ticks, spe_wf_v = FindSPEGradient(wf, base, rms, **kwargs)
    else:
        ampls, ticks, spe_wf_v = FindSPEThreshold(wf, base, rms, **kwargs)
    # ensure SPE waveforms are numpy arrays and consistent length
    spe_wf_out = []
    target_len = kwargs.get('bufferL', DEFAULT_SPE_BUFFER_L) + kwargs.get('bufferR', DEFAULT_SPE_BUFFER_R) + 1
    for seg in spe_wf_v:
        if seg is None:
            continue
        seg = np.asarray(seg, dtype=float)
        if seg.size != target_len:
            seg = np.pad(seg, (0, max(0, target_len - seg.size)), mode='constant', constant_values=0)
            seg = seg[:target_len]
        spe_wf_out.append(seg)
    return base, rms, None, np.array(ampls), np.array(ticks), spe_wf_out
