"""
Time-series reconstruction and image encoding (CWT, GASF, GADF, MTF) of Sentinel-2 index series.

Each index series is reconstructed to a daily series, encoded into four 128 x 128 images, and each
image is min-max scaled to [0, 1]. Four indices x four encodings give a 16-band image stack.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import signal as sp_signal
from pyts.image import GramianAngularField, MarkovTransitionField
from ssqueezepy import ssq_cwt

# ── settings used in the study ───────────────────────────────────────────────
INDICES = ['evi', 'ndvi', 'ndwi', 'lswi']
VAL_RANGES = {'evi': (0.0, 1.0), 'ndvi': (-1.0, 1.0), 'ndwi': (-1.0, 1.0), 'lswi': (-1.0, 1.0)}
ENCODINGS = ['cwt', 'gasf', 'gadf', 'mtf']
IMAGE_SIZE = (128, 128)

SG_WINDOW, SG_ORDER = 99, 3          # Savitzky-Golay filter on the daily series (days, polynomial order)
MIN_VALID = 4                        # minimum valid observations per index

MORLET_MU = 6                        # Morlet wavelet parameter
PERIOD_MIN, PERIOD_MAX = 100.0, 700.0  # period band kept from the CWT (ssqueezepy period, days)

GAF_LEN = 128                        # series length before GASF / GADF
GAF_RANGE = (-1, 1)
MTF_LEN, MTF_BINS, MTF_STRATEGY = 128, 4, 'quantile'


# ── reconstruction ───────────────────────────────────────────────────────────
def preprocess_daily(values, obs_days, n_days, val_range):
    """(N, n_obs) observations -> (N, n_days) daily series.
    Out-of-range values are masked, gaps are linearly interpolated, and the daily series is smoothed
    with a Savitzky-Golay filter."""
    vals = np.asarray(values, dtype=np.float64)
    vals = np.atleast_2d(vals).copy()
    lo, hi = val_range
    vals[~np.isfinite(vals) | (vals < lo) | (vals > hi)] = np.nan
    df = pd.DataFrame(vals.T, index=np.asarray(obs_days, dtype=np.float64))
    df = df.reindex(np.arange(n_days, dtype=np.float64))
    df = df.interpolate(method='index', limit_direction='both')
    daily = df.values.T
    win = SG_WINDOW - (1 - SG_WINDOW % 2)
    if daily.shape[1] >= win and win > SG_ORDER:
        daily = sp_signal.savgol_filter(daily, window_length=win, polyorder=SG_ORDER, axis=1)
    return np.nan_to_num(daily, nan=0.0).astype(np.float32)


# ── encoders ─────────────────────────────────────────────────────────────────
def resample_series(x, L):
    """(N, T) -> (N, L) by linear interpolation at L equally spaced points."""
    N, T = x.shape
    xp, xs = np.arange(T), np.linspace(0, T - 1, L)
    return np.stack([np.interp(xs, xp, x[i]) for i in range(N)])


def encode_gaf(x, method):
    """method = 'summation' (GASF) or 'difference' (GADF)."""
    X = resample_series(x, GAF_LEN)
    return GramianAngularField(image_size=GAF_LEN, method=method,
                               sample_range=GAF_RANGE).fit_transform(X).astype(np.float32)


def encode_mtf(x):
    X = resample_series(x, MTF_LEN)
    return MarkovTransitionField(image_size=MTF_LEN, n_bins=MTF_BINS,
                                 strategy=MTF_STRATEGY).fit_transform(X).astype(np.float32)


def morlet_scales(T):
    """Scales of the ssqueezepy Morlet CWT whose period lies in [PERIOD_MIN, PERIOD_MAX];
    row 0 = longest period."""
    _, _, freqs, scales = ssq_cwt(np.zeros(T), wavelet=('morlet', {'mu': MORLET_MU}), fs=1.0)
    scales = np.asarray(scales, dtype=np.float64).ravel()
    freqs = np.abs(np.asarray(freqs, dtype=np.float64)).ravel()
    if freqs[0] > freqs[-1]:
        scales, freqs = scales[::-1].copy(), freqs[::-1].copy()
    with np.errstate(divide='ignore'):
        periods = 1.0 / freqs
    keep = np.where((periods >= PERIOD_MIN) & (periods <= PERIOD_MAX))[0]
    return scales[keep[0]:keep[-1] + 1]


def encode_cwt(x, scales):
    """(N, T) -> (N, S, T) modulus of the Morlet CWT (FFT convolution, kernel length min(10 s + 1, T))."""
    N, T = x.shape
    kernels = []
    for s in scales:
        M = min(int(10 * s) + 1, T)
        t = (np.arange(M, dtype=np.float64) - (M - 1) / 2) / s
        psi = np.sqrt(1.0 / s) * np.exp(1j * MORLET_MU * t) * np.exp(-0.5 * t ** 2) * np.pi ** -0.25
        k = np.conj(psi)[::-1]
        kernels.append((k.real.astype(np.float32), k.imag.astype(np.float32), (M - 1) // 2))
    n_fft = int(2 ** np.ceil(np.log2(T + max(len(k[0]) for k in kernels))))
    sig_f = np.fft.rfft(x.astype(np.float32), n=n_fft, axis=1)
    out = np.zeros((N, len(scales), T), dtype=np.float32)
    for i, (kr, ki, st) in enumerate(kernels):
        wr = np.fft.irfft(sig_f * np.fft.rfft(kr, n=n_fft), n=n_fft, axis=1)[:, st:st + T]
        wi = np.fft.irfft(sig_f * np.fft.rfft(ki, n=n_fft), n=n_fft, axis=1)[:, st:st + T]
        out[:, i] = np.sqrt(wr ** 2 + wi ** 2)
    return out


def resize(a, size=IMAGE_SIZE):
    t = torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(1).float()
    return F.interpolate(t, size=size, mode='area').squeeze(1).numpy().astype(np.float32)


def minmax_per_image(a):
    flat = a.reshape(len(a), -1)
    mn, mx = flat.min(1).reshape(-1, 1, 1), flat.max(1).reshape(-1, 1, 1)
    return ((a - mn) / (mx - mn + 1e-8)).astype(np.float32)


def encode_series(daily, scales):
    """(N, T) daily series -> (N, 4, 128, 128) in the order of ENCODINGS."""
    T = daily.shape[1]
    ims = {'cwt': encode_cwt(daily, scales), 'gasf': encode_gaf(daily, 'summation'),
           'gadf': encode_gaf(daily, 'difference'), 'mtf': encode_mtf(daily)}
    out = np.empty((len(daily), len(ENCODINGS)) + IMAGE_SIZE, dtype=np.float32)
    for j, e in enumerate(ENCODINGS):
        im = ims[e] if ims[e].shape[1:] == IMAGE_SIZE else resize(ims[e])
        out[:, j] = minmax_per_image(im)
    return out


def build_16band(raw, obs_days, n_days):
    """raw = {index: (N, n_obs)} -> (N, 16, 128, 128) and band names (index_encoding)."""
    scales = morlet_scales(n_days)
    bands, names = [], []
    for ix in INDICES:
        daily = preprocess_daily(raw[ix], obs_days, n_days, VAL_RANGES[ix])
        bands.append(encode_series(daily, scales))
        names += [f'{ix}_{e}' for e in ENCODINGS]
    return np.concatenate(bands, axis=1), names
