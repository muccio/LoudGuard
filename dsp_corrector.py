from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import numpy as np
from scipy import ndimage, signal
import soundfile as sf
import dsp_meter
from dsp_meter import MeterResult


@dataclass(slots=True)
class CorrectionResult:
    input_path: str
    output_path: str
    passed: bool
    mode: str
    max_gr_db: float
    applied_gain_db: float
    anld: MeterResult
    vrfy: MeterResult


def _soft_knee_down(over_db: np.ndarray, knee_db: float = 2.0) -> np.ndarray:
    half_k = 0.5 * knee_db
    out = np.zeros_like(over_db)
    in_knee = (over_db > -half_k) & (over_db < half_k)
    above = over_db >= half_k
    out[in_knee] = ((over_db[in_knee] + half_k) ** 2) / (2.0 * knee_db)
    out[above] = over_db[above]
    return out


def _apply_macro_guard(
    audio: np.ndarray,
    fs: int,
    anld: MeterResult,
    target_lufs: float,
    max_lra: float | None,
    max_st: float | None,
) -> tuple[np.ndarray, float, MeterResult]:
    x = audio.copy()
    cur_meter = anld
    n = x.shape[0]
    t_samples = np.arange(n, dtype=np.float64) / float(fs)
    total_gain_sample_db = np.zeros(n, dtype=np.float64)

    for _ in range(4):
        delta_est = target_lufs - cur_meter.integrated
        need_lra = (max_lra is not None) and (cur_meter.lra > max_lra - 0.15)
        need_st = (max_st is not None) and ((cur_meter.short_term_max + delta_est) > max_st - 0.15)
        if not (need_lra or need_st):
            break

        t_st = cur_meter.st_timeline_times
        l_st = cur_meter.st_timeline_vals
        if l_st.size < 2:
            break

        dt = float(t_st[1] - t_st[0]) if t_st.size > 1 else 0.1
        fs_st = 1.0 / max(dt, 1e-3)
        z_st = 10.0 ** ((l_st + 0.691) / 10.0)
        abs_mask = l_st >= -70.0
        if not np.any(abs_mask):
            break
        lra_rel_gate = -0.691 + 10.0 * np.log10(max(float(np.mean(z_st[abs_mask])), 1e-16)) - 20.0
        gate_thresh = min(cur_meter.integrated - 20.0, lra_rel_gate)

        w_active = np.clip((l_st - gate_thresh) / 3.0, 0.0, 1.0)
        w_active[l_st <= gate_thresh] = 0.0

        active_mask = l_st > gate_thresh
        if np.count_nonzero(active_mask) < 2:
            break

        g_db = np.zeros_like(l_st)
        if need_lra and max_lra is not None and cur_meter.lra > 1e-3:
            l_act = l_st[active_mask]
            p10 = float(np.percentile(l_act, 10))
            p95 = float(np.percentile(l_act, 95))
            pivot = 0.5 * (p10 + p95)
            spread = max(p95 - p10, cur_meter.lra, 1e-3)
            ratio = float(np.clip((max_lra * 0.80) / spread, 0.10, 0.95))
            diff = l_st - pivot
            raw_delta = (ratio - 1.0) * diff
            g_lra = np.where(raw_delta >= 0.0, 10.0 * np.tanh(raw_delta / 10.0), raw_delta)
            g_db += g_lra

        if max_st is not None:
            l_pred = l_st + g_db * w_active
            z_pred = 10.0 ** ((l_pred[active_mask] + 0.691) / 10.0)
            int_pred = -0.691 + 10.0 * np.log10(max(float(np.mean(z_pred)), 1e-16))
            shift_pred = target_lufs - int_pred
            st_ceil = (max_st - 0.30) - shift_pred
            g_db -= _soft_knee_down((l_st + g_db) - st_ceil, knee_db=2.0)

        g_db *= w_active
        sigma_frames = max(1.0, 2.0 * fs_st)
        g_smooth = ndimage.gaussian_filter1d(g_db, sigma=sigma_frames, mode="nearest")

        g_samp = np.interp(t_samples, t_st, g_smooth)
        total_gain_sample_db += g_samp
        x = audio * (10.0 ** (total_gain_sample_db / 20.0))[:, None]
        cur_meter = dsp_meter.analyze_array(x, fs)

    macro_gr_db = float(max(0.0, -np.min(total_gain_sample_db)))
    return x, macro_gr_db, cur_meter


def _dual_release_envelope(g_min: np.ndarray, fs_os: int) -> np.ndarray:
    n_os = len(g_min)
    decim = max(1, fs_os // 12000)
    pad = (-n_os) % decim
    g_pad = np.pad(g_min, (0, pad), constant_values=1.0) if pad else g_min
    g_dec = np.min(g_pad.reshape(-1, decim), axis=1)
    fs_dec = fs_os / float(decim)

    a_fast = float(np.exp(-1.0 / (0.025 * fs_dec)))
    a_slow = float(np.exp(-1.0 / (0.220 * fs_dec)))
    a_sus = float(np.exp(-1.0 / (0.045 * fs_dec)))

    n_dec = len(g_dec)
    out_dec = np.empty(n_dec, dtype=np.float64)
    gf = 1.0
    gs = 1.0
    sus = 0.0
    b_fast = 1.0 - a_fast
    b_slow = 1.0 - a_slow
    b_sus = 1.0 - a_sus

    for i in range(n_dec):
        v = float(g_dec[i])
        gf = v if v < gf else (a_fast * gf + b_fast * v)
        gs = v if v < gs else (a_slow * gs + b_slow * v)
        sus = a_sus * sus + b_sus * (1.0 - v)
        w = 1.0 if sus >= 0.08 else (sus / 0.08 if sus > 0.01 else 0.0)
        g_dual = gf * (1.0 - w) + min(gf, gs) * w
        out_dec[i] = g_dual

    idx_dec = np.arange(n_dec, dtype=np.float64) * decim + 0.5 * (decim - 1)
    idx_os = np.arange(n_os, dtype=np.float64)
    g_rel = np.interp(idx_os, idx_dec, out_dec)
    return np.minimum(g_rel, g_min)


def limit_true_peak(audio: np.ndarray, fs: int, ceiling_db: float) -> tuple[np.ndarray, float]:
    x = np.asarray(audio, dtype=np.float64)
    was_1d = x.ndim == 1
    if was_1d:
        x = x[:, None]

    safety_db = ceiling_db - 0.05
    ceiling_lin = 10.0 ** (safety_db / 20.0)
    up = 4 if fs <= 48000 else 2
    fs_os = fs * up

    x_os = signal.resample_poly(x, up, 1, axis=0, window=("kaiser", 8.6))
    env = np.max(np.abs(x_os), axis=1)
    if env.size == 0 or float(np.max(env)) <= ceiling_lin:
        return (x[:, 0].copy() if was_1d else x.copy()), 0.0

    g_raw = np.minimum(1.0, ceiling_lin / np.maximum(env, ceiling_lin))

    win_la = max(3, int(round(0.0025 * fs_os)))
    if win_la % 2 == 0:
        win_la += 1
    g_min = ndimage.minimum_filter1d(g_raw, size=win_la, mode="constant", cval=1.0)

    g_rel = _dual_release_envelope(g_min, fs_os)

    win_att = max(3, int(round(0.0015 * fs_os)))
    if win_att % 2 == 0:
        win_att += 1
    hann = np.hanning(win_att + 2)[1:-1]
    hann /= np.sum(hann)
    pad_w = win_att // 2
    g_padded = np.pad(g_rel, (pad_w, pad_w), mode="edge")
    g_smooth = signal.fftconvolve(g_padded, hann, mode="valid")[: len(g_raw)]
    g_final = np.minimum(g_smooth, g_raw)

    y_os = x_os * g_final[:, None]
    y = signal.resample_poly(y_os, 1, up, axis=0, window=("kaiser", 8.6))
    if y.shape[0] > x.shape[0]:
        y = y[: x.shape[0]]
    elif y.shape[0] < x.shape[0]:
        y = np.pad(y, ((0, x.shape[0] - y.shape[0]), (0, 0)))

    y_chk_os = signal.resample_poly(y, up, 1, axis=0, window=("kaiser", 8.6))
    post_tp_lin = float(np.max(np.abs(y_chk_os)))
    hard_ceil_lin = 10.0 ** (ceiling_db / 20.0)
    extra_gr_db = 0.0
    if post_tp_lin > hard_ceil_lin:
        clamp_gain = (hard_ceil_lin * (10.0 ** (-0.01 / 20.0))) / post_tp_lin
        y *= clamp_gain
        extra_gr_db = float(-20.0 * np.log10(clamp_gain))

    min_g = max(float(np.min(g_final)), 1e-6)
    max_gr_db = float(-20.0 * np.log10(min_g)) + extra_gr_db
    return (y[:, 0] if was_1d else y), max_gr_db


def _solve_closed_loop_limiter(
    x_in: np.ndarray,
    fs: int,
    lufs_in: float,
    target_lufs: float,
    target_tp: float,
    tolerance_lu: float,
) -> tuple[np.ndarray, float, float]:
    delta_db = target_lufs - lufs_in
    b_lo = delta_db - 1.0
    b_hi = delta_db + 12.0
    have_lo = False
    have_hi = False

    def eval_gain(g_db: float) -> tuple[float, np.ndarray, float]:
        scaled = x_in * (10.0 ** (g_db / 20.0))
        y_lim, gr_db = limit_true_peak(scaled, fs, target_tp)
        err = dsp_meter.measure_integrated(y_lim, fs) - target_lufs
        return err, y_lim, gr_db

    g_prev = float(np.clip(delta_db, b_lo, b_hi))
    err_prev, best_y, best_gr = eval_gain(g_prev)
    best_err = abs(err_prev)
    best_g = g_prev
    if best_err <= tolerance_lu:
        return best_y, best_gr, best_g

    if err_prev < 0.0:
        b_lo = max(b_lo, g_prev)
        have_lo = True
    else:
        b_hi = min(b_hi, g_prev)
        have_hi = True

    step = -err_prev * 1.08
    if abs(step) < 0.05:
        step = 0.25 if err_prev < 0.0 else -0.25
    g_curr = float(np.clip(g_prev + step, b_lo, b_hi))

    for _ in range(5):
        err_curr, y_curr, gr_curr = eval_gain(g_curr)
        if abs(err_curr) < best_err:
            best_err = abs(err_curr)
            best_y = y_curr
            best_gr = gr_curr
            best_g = g_curr
        if abs(err_curr) <= tolerance_lu:
            break

        if err_curr < 0.0:
            b_lo = max(b_lo, g_curr)
            have_lo = True
        else:
            b_hi = min(b_hi, g_curr)
            have_hi = True

        denom = err_curr - err_prev
        if abs(denom) > 1e-5:
            g_next = g_curr - err_curr * (g_curr - g_prev) / denom
        else:
            g_next = 0.5 * (b_lo + b_hi)

        if have_lo and have_hi:
            margin = 0.02 * (b_hi - b_lo)
            if g_next <= b_lo + margin or g_next >= b_hi - margin or abs(err_curr) > 0.92 * abs(err_prev):
                g_next = 0.5 * (b_lo + b_hi)
        else:
            if err_curr < 0.0 and g_next <= g_curr:
                g_next = min(b_hi, g_curr + max(-err_curr * 1.25, 0.5))
            elif err_curr > 0.0 and g_next >= g_curr:
                g_next = max(b_lo, g_curr - max(err_curr * 1.25, 0.5))
            g_next = float(np.clip(g_next, b_lo, b_hi))

        g_prev, err_prev = g_curr, err_curr
        g_curr = float(g_next)

    return best_y, best_gr, best_g


def _apply_tpdf_dither(audio: np.ndarray, subtype: str, seed: int = 2026) -> np.ndarray:
    sub = subtype.upper()
    if "PCM_16" in sub:
        lsb = 1.0 / 32768.0
    elif "PCM_24" in sub:
        lsb = 1.0 / 8388608.0
    else:
        return audio
    rng = np.random.default_rng(seed)
    noise = (rng.random(audio.shape) - rng.random(audio.shape)) * lsb
    return np.clip(audio + noise, -1.0, 1.0 - lsb)


def correct_array(
    audio: np.ndarray,
    fs: int,
    target_lufs: float,
    target_tp: float,
    tolerance_lu: float = 0.05,
    max_lra: float | None = None,
    max_st: float | None = None,
) -> tuple[np.ndarray, MeterResult, str, float, float]:
    x = np.asarray(audio, dtype=np.float64)
    was_1d = x.ndim == 1
    if was_1d:
        x = x[:, None]

    anld = dsp_meter.analyze_array(x, fs)
    delta_db = target_lufs - anld.integrated

    tp_ok = (anld.true_peak + delta_db) <= (target_tp - 0.01)
    lra_ok = (max_lra is None) or (anld.lra <= max_lra)
    st_ok = (max_st is None) or ((anld.short_term_max + delta_db) <= max_st)

    if tp_ok and lra_ok and st_ok:
        out = x * (10.0 ** (delta_db / 20.0))
        return (out[:, 0] if was_1d else out), anld, "LINEAR", 0.0, delta_db

    used_macro = not (lra_ok and st_ok)
    macro_gr = 0.0
    cur_x = x
    cur_meter = anld

    if used_macro:
        cur_x, macro_gr, cur_meter = _apply_macro_guard(x, fs, anld, target_lufs, max_lra, max_st)

    y_out, lim_gr, g_db = _solve_closed_loop_limiter(
        cur_x, fs, cur_meter.integrated, target_lufs, target_tp, tolerance_lu
    )
    mode = "MACRO+LIMITER" if used_macro else "LIMITER"
    total_gr = max(macro_gr, lim_gr)
    return (y_out[:, 0] if was_1d else y_out), anld, mode, total_gr, g_db


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    target_lufs: float = -23.0,
    target_tp: float = -1.0,
    tolerance_lu: float = 0.05,
    max_lra: float | None = None,
    max_st: float | None = None,
    dither: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> CorrectionResult:
    in_p = Path(input_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("ANLD")
    info = sf.info(str(in_p))
    audio, fs = sf.read(str(in_p), dtype="float64", always_2d=True)

    if progress_cb:
        progress_cb("COLD")
    corrected, anld, mode, max_gr_db, applied_gain_db = correct_array(
        audio,
        fs,
        target_lufs=target_lufs,
        target_tp=target_tp,
        tolerance_lu=tolerance_lu,
        max_lra=max_lra,
        max_st=max_st,
    )

    out_audio = _apply_tpdf_dither(corrected, info.subtype) if dither else corrected
    sf.write(str(out_p), out_audio, fs, format=info.format, subtype=info.subtype)

    if progress_cb:
        progress_cb("VRFY")
    vrfy = dsp_meter.analyze(out_p)
    passed = (
        bool(np.isfinite(vrfy.integrated))
        and bool(np.isfinite(vrfy.true_peak))
        and abs(vrfy.integrated - target_lufs) <= 0.1
        and vrfy.true_peak <= target_tp + 0.02
    )
    return CorrectionResult(
        input_path=str(in_p),
        output_path=str(out_p),
        passed=passed,
        mode=mode,
        max_gr_db=max_gr_db,
        applied_gain_db=applied_gain_db,
        anld=anld,
        vrfy=vrfy,
    )
