from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy import signal
import soundfile as sf


@dataclass(slots=True)
class MeterResult:
    integrated: float
    short_term_max: float
    momentary_max: float
    true_peak: float
    lra: float
    st_timeline_times: np.ndarray
    st_timeline_vals: np.ndarray


def k_weighting_sos(fs: int | float) -> np.ndarray:
    fs = float(fs)
    f0_1 = 1681.974450955533
    g_1 = 3.999843853973347
    q_1 = 0.7071752369554196
    k1 = np.tan(np.pi * f0_1 / fs)
    vh = 10.0 ** (g_1 / 20.0)
    vb = vh ** 0.4996667741545416
    a0_1 = 1.0 + k1 / q_1 + k1 * k1
    sos1 = [
        (vh + vb * k1 / q_1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - vh) / a0_1,
        (vh - vb * k1 / q_1 + k1 * k1) / a0_1,
        1.0,
        2.0 * (k1 * k1 - 1.0) / a0_1,
        (1.0 - k1 / q_1 + k1 * k1) / a0_1,
    ]

    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k48 = np.tan(np.pi * f0_2 / 48000.0)
    vh_hp = 1.0 + k48 / q_2 + k48 * k48
    k2 = np.tan(np.pi * f0_2 / fs)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    sos2 = [
        vh_hp / a0_2,
        -2.0 * vh_hp / a0_2,
        vh_hp / a0_2,
        1.0,
        2.0 * (k2 * k2 - 1.0) / a0_2,
        (1.0 - k2 / q_2 + k2 * k2) / a0_2,
    ]
    return np.array([sos1, sos2], dtype=np.float64)


def _channel_weights(n_channels: int) -> np.ndarray:
    if n_channels == 1:
        return np.array([1.0], dtype=np.float64)
    if n_channels == 2:
        return np.array([1.0, 1.0], dtype=np.float64)
    if n_channels == 6:
        return np.array([1.0, 1.0, 1.0, 0.0, 1.41, 1.41], dtype=np.float64)
    return np.ones(n_channels, dtype=np.float64)


def _ensure_2d_f64(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    return x[:, None] if x.ndim == 1 else x


def _block_powers(power_1d: np.ndarray, win: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(power_1d)
    if n == 0:
        return np.array([0], dtype=np.int64), np.array([0.0], dtype=np.float64)
    if n < win:
        return np.array([0], dtype=np.int64), np.array([float(np.mean(power_1d))], dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(power_1d, out=cs[1:])
    starts = np.arange(0, n - win + 1, hop, dtype=np.int64)
    means = (cs[starts + win] - cs[starts]) / float(win)
    return starts, np.maximum(means, 0.0)


def _gated_integrated(z_m: np.ndarray) -> float:
    l_m = -0.691 + 10.0 * np.log10(np.maximum(z_m, 1e-16))
    mask_abs = l_m > -70.0
    if not np.any(mask_abs):
        return -120.0
    z_abs = float(np.mean(z_m[mask_abs]))
    gamma_r = -0.691 + 10.0 * np.log10(max(z_abs, 1e-16)) - 10.0
    mask_rel = mask_abs & (l_m > gamma_r)
    if not np.any(mask_rel):
        return -120.0
    return float(-0.691 + 10.0 * np.log10(max(float(np.mean(z_m[mask_rel])), 1e-16)))


def measure_integrated(audio: np.ndarray, fs: int) -> float:
    x = _ensure_2d_f64(audio)
    y = signal.sosfilt(k_weighting_sos(fs), x, axis=0)
    p = (y * y) @ _channel_weights(x.shape[1])
    win_m = max(1, int(round(0.4 * fs)))
    hop = max(1, int(round(0.1 * fs)))
    _, z_m = _block_powers(p, win_m, hop)
    return _gated_integrated(z_m)


def measure_true_peak(audio: np.ndarray, fs: int) -> float:
    x = _ensure_2d_f64(audio)
    if x.size == 0:
        return -240.0
    up = 4 if fs <= 48000 else 2
    x_os = signal.resample_poly(x, up, 1, axis=0, window=("kaiser", 8.6))
    max_tp = float(np.max(np.abs(x_os)))
    return float(20.0 * np.log10(max_tp + 1e-12))


def analyze_array(audio: np.ndarray, fs: int) -> MeterResult:
    x = _ensure_2d_f64(audio)
    n = x.shape[0]
    sos = k_weighting_sos(fs)
    y = signal.sosfilt(sos, x, axis=0)
    p = (y * y) @ _channel_weights(x.shape[1])

    hop = max(1, int(round(0.1 * fs)))
    win_m = max(1, int(round(0.4 * fs)))
    win_st = max(1, int(round(3.0 * fs)))

    _, z_m = _block_powers(p, win_m, hop)
    l_m = -0.691 + 10.0 * np.log10(np.maximum(z_m, 1e-16))
    integrated = _gated_integrated(z_m)
    momentary_max = float(np.max(l_m)) if l_m.size else -120.0

    starts_st, z_st = _block_powers(p, win_st, hop)
    l_st = -0.691 + 10.0 * np.log10(np.maximum(z_st, 1e-16))
    short_term_max = float(np.max(l_st)) if l_st.size else -120.0
    eff_win = min(n, win_st)
    st_times = (starts_st.astype(np.float64) + 0.5 * eff_win) / float(fs)

    mask_abs_st = l_st >= -70.0
    if np.count_nonzero(mask_abs_st) >= 2:
        z_abs_st = float(np.mean(z_st[mask_abs_st]))
        gamma_r_st = -0.691 + 10.0 * np.log10(max(z_abs_st, 1e-16)) - 20.0
        l_gated = l_st[mask_abs_st & (l_st >= gamma_r_st)]
        lra = float(np.percentile(l_gated, 95) - np.percentile(l_gated, 10)) if l_gated.size >= 2 else 0.0
    else:
        lra = 0.0

    true_peak = measure_true_peak(x, fs)
    return MeterResult(
        integrated=integrated,
        short_term_max=short_term_max,
        momentary_max=momentary_max,
        true_peak=true_peak,
        lra=lra,
        st_timeline_times=st_times,
        st_timeline_vals=l_st,
    )


def analyze(source: str | Path | np.ndarray, fs: int | None = None) -> MeterResult:
    if isinstance(source, (str, Path)):
        audio, sr = sf.read(str(source), dtype="float64", always_2d=True)
        return analyze_array(audio, sr)
    if fs is None:
        raise ValueError("Sample rate fs is required when analyzing an array.")
    return analyze_array(source, fs)
