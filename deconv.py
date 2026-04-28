import numpy as np
from numpy.fft import fft, ifft


"""
Deconvolution helper utilities.
- build_spe_kernel: average SPE waveforms into kernel
- compute_frequency_responses: H, noise PSD, SNR
- wiener_deconvolution: perform Wiener deconv using estimated SNR
- run_all: small end-to-end to save kernel.txt, noise.txt, snr.txt and produce a plot

Designed to be imported by SIGNAL-DECONVOLUTION.ipynb or run standalone.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from waveform import pulsefinding as pf
except ImportError:
    import pulsefinding as pf

EPS = 1e-12


def build_spe_kernel(spe_wf_v, normalize_peak=True):
    arr = np.array(spe_wf_v)
    if arr.size == 0:
        raise ValueError("No SPE waveforms provided")
    kernel = np.nanmean(arr, axis=0)
    kernel = kernel - np.mean(kernel)
    if normalize_peak:
        peak = np.max(np.abs(kernel))
        if peak > 0:
            kernel = kernel / peak
    return kernel


def compute_frequency_responses(kernel, baseline_segments, nfft=1024, fs=1.0):
    # kernel frequency response
    H = np.fft.rfft(kernel, n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    # noise PSD: average |FFT|^2 of baseline segments
    if len(baseline_segments) == 0:
        noise_psd = np.abs(H) * 0.0 + EPS
    else:
        spec_accum = np.zeros_like(H, dtype=float)
        for seg in baseline_segments:
            seg = np.asarray(seg)
            segf = np.fft.rfft(seg - np.mean(seg), n=nfft)
            spec_accum += (np.abs(segf) ** 2)
        noise_psd = spec_accum / max(1, len(baseline_segments))
        # ensure non-zero
        noise_psd = noise_psd + EPS
    # SNR as |H|^2 / noise_psd
    S = (np.abs(H) ** 2) / noise_psd
    return freqs, H, noise_psd, S


def wiener_deconvolution(y, kernel, noise_psd=None, spe_ampl_v=None, nfft=1024, fs=1.0, lambd=None, **kwargs):
    """Backward-compatible Wiener deconvolution.

    Supports both the newer signature using an estimated noise PSD and the
    older notebook call style that passes `lambd=...`.
    """
    # Estimate signal variance from SPE amplitudes
    y = np.asarray(y)
    nfft = max(int(nfft), len(y))
    if spe_ampl_v is None:
        spe_ampl_v = np.array([])
    spe_ampl_v = np.asarray(spe_ampl_v)
    if spe_ampl_v.size == 0:
        sigma_x2 = 1.0
    else:
        sigma_x2 = np.var(spe_ampl_v) if spe_ampl_v.size > 1 else (np.mean(spe_ampl_v ** 2) + EPS)
    sigma_x2 = max(sigma_x2, EPS)
    # FFTs
    Y = np.fft.rfft(y - np.mean(y), n=nfft)
    H = np.fft.rfft(kernel, n=nfft)
    H2 = (np.abs(H) ** 2)
    if lambd is not None:
        # older form: scalar regularization lambda
        G = np.conj(H) / (H2 + float(lambd))
    else:
        if noise_psd is None:
            noise_psd = np.ones_like(H2) * EPS
        noise_psd = np.asarray(noise_psd)
        if noise_psd.size != H2.size:
            noise_psd = np.resize(noise_psd, H2.size)
        # Wiener filter: G = H* / (H2 + Sn / Sx)
        G = np.conj(H) / (H2 + (noise_psd / sigma_x2))
    X_hat_f = G * Y
    x_hat = np.fft.irfft(X_hat_f, n=nfft)
    # return trimmed to original length and real
    return np.real(x_hat[: len(y)])


def wiener_deconvolution_SNR(y, kernel, snr, nfft=1024):
    """Backward-compatible wrapper that uses a supplied SNR spectrum.

    The older notebook expects this function name. Here we apply the
    frequency-domain Wiener form directly using the supplied SNR curve.
    """
    y = np.asarray(y)
    nfft = max(int(nfft), len(y))
    kernel = np.asarray(kernel)
    snr = np.asarray(snr)
    Y = np.fft.rfft(y - np.mean(y), n=nfft)
    H = np.fft.rfft(kernel, n=nfft)
    H2 = (np.abs(H) ** 2)
    snr = np.asarray(snr)
    if snr.size != H2.size:
        snr = np.resize(snr, H2.size)
    # Wiener-like filter: H* * SNR / (1 + SNR)
    G = np.conj(H) * (snr / (1.0 + snr))
    X_hat_f = G * Y / (H2 + EPS)
    x_hat = np.fft.irfft(X_hat_f, n=nfft)
    return np.real(x_hat[: len(y)])


def save_freq_response(freqs, values, path):
    # save two-column text: freq, magnitude
    data = np.vstack([freqs, values]).T
    np.savetxt(path, data, header='freq value', comments='')


def collect_spe_and_baselines(csv_path, waveform_cols=('wf_00',), max_rows=1000, max_spe=500):
    df = pd.read_csv(csv_path)
    spe_wf_v = []
    spe_ampl_v = []
    baseline_segments = []
    for idx, row in df.iterrows():
        if idx >= max_rows:
            break
        try:
            wf = pf._to_array(row[waveform_cols[0]])
        except Exception:
            continue
        base, rms = pf.GetBaselineAndRMS(wf)
        # collect baseline segment (first BASELINE_TICKS or full first 64 samples)
        seg = wf[: max(pf.BASELINE_TICKS, 64)]
        baseline_segments.append(seg)
        # run GetSPE to find peaks
        try:
            base2, rms2, spectr, ampls, ticks, wfks = pf.GetSPE(wf, DEBUG=False)
        except Exception:
            continue
        for a, wfk in zip(ampls, wfks):
            if wfk is None:
                continue
            spe_ampl_v.append(a)
            spe_wf_v.append(wfk)
            if len(spe_wf_v) >= max_spe:
                break
        if len(spe_wf_v) >= max_spe:
            break
    spe_ampl_v = np.array(spe_ampl_v)
    return spe_wf_v, spe_ampl_v, baseline_segments


def run_all(
    csv_path='pmt_waveforms.csv',
    waveform_col='wf_00',
    out_dir='.',
    nfft=1024,
    max_rows=1000,
    max_spe=500,
):
    csv_full = csv_path if os.path.isabs(csv_path) else os.path.join(os.path.dirname(__file__), csv_path)
    spe_wf_v, spe_ampl_v, baseline_segments = collect_spe_and_baselines(csv_full, (waveform_col,), max_rows=max_rows, max_spe=max_spe)
    if len(spe_wf_v) == 0:
        raise RuntimeError('No SPE waveforms found; tune pulse finder parameters or provide more data')
    kernel = build_spe_kernel(spe_wf_v, normalize_peak=True)
    freqs, H, noise_psd, S = compute_frequency_responses(kernel, baseline_segments, nfft=nfft)
    # save outputs
    os.makedirs(out_dir, exist_ok=True)
    save_freq_response(freqs, np.abs(H), os.path.join(out_dir, 'kernel.txt'))
    save_freq_response(freqs, noise_psd, os.path.join(out_dir, 'noise.txt'))
    save_freq_response(freqs, S, os.path.join(out_dir, 'snr.txt'))
    # produce deconvolution example for first waveform
    df = pd.read_csv(csv_full)
    out_png = None
    for idx, row in df.iterrows():
        try:
            wf = pf._to_array(row[waveform_col])
        except Exception:
            continue
        # perform deconv
        xhat = wiener_deconvolution(wf, kernel, noise_psd, spe_ampl_v, nfft=nfft)
        # plot overlay
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        t = np.arange(len(wf))
        ax[0].plot(t, wf, label='raw')
        ax[0].plot(t, xhat, label='deconvolved')
        ax[0].legend()
        ax[0].set_title('Raw waveform and Wiener deconvolution')
        # show kernel
        ax[1].plot(np.arange(len(kernel)), kernel)
        ax[1].set_title('SPE Kernel (normalized)')
        plt.tight_layout()
        out_png = os.path.join(out_dir, 'deconv_overlay.png')
        fig.savefig(out_png)
        plt.close(fig)
        break
    return {
        'kernel': kernel,
        'freqs': freqs,
        'H': H,
        'noise_psd': noise_psd,
        'SNR': S,
        'spe_ampl_v': spe_ampl_v,
        'overlay_png': out_png,
    }


if __name__ == '__main__':
    run_all(csv_path='pmt_waveforms.csv', out_dir='.')
