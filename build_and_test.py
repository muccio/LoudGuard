from __future__ import annotations
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import dsp_corrector
import dsp_meter


def _gen_quiet_tone(fs: int, dur: float = 6.0) -> np.ndarray:
    t = np.arange(int(fs * dur), dtype=np.float64) / fs
    sig_l = 0.035 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.020 * np.sin(2.0 * np.pi * 100.0 * t)
    sig_r = 0.035 * np.cos(2.0 * np.pi * 1000.0 * t) + 0.020 * np.sin(2.0 * np.pi * 100.0 * t + 0.4)
    return np.column_stack([sig_l, sig_r])


def _gen_dynamic_drums_and_sub(fs: int, dur: float = 8.0) -> np.ndarray:
    rng = np.random.default_rng(17704)
    n = int(fs * dur)
    t = np.arange(n, dtype=np.float64) / fs
    bed_l = 0.14 * np.sin(2.0 * np.pi * 55.0 * t) + 0.08 * np.sin(2.0 * np.pi * 220.0 * t)
    bed_r = 0.14 * np.sin(2.0 * np.pi * 55.0 * t) + 0.08 * np.cos(2.0 * np.pi * 220.0 * t)
    x = np.column_stack([bed_l, bed_r])

    hit_interval = int(0.5 * fs)
    hit_len = int(0.08 * fs)
    ht = np.arange(hit_len, dtype=np.float64) / fs
    env = np.exp(-ht / 0.012)
    for start in range(int(0.2 * fs), n - hit_len, hit_interval):
        burst = rng.standard_normal((hit_len, 2)) * 0.35 + np.sin(2.0 * np.pi * (fs * 0.25) * ht + 0.25 * np.pi)[:, None] * 0.45
        punch = np.sin(2.0 * np.pi * 95.0 * ht)[:, None] * 0.35
        x[start : start + hit_len] += (burst + punch) * env[:, None]

    peak = float(np.max(np.abs(x)))
    return x * (0.78 / max(peak, 1e-6))


def _gen_wide_lra(fs: int) -> np.ndarray:
    rng = np.random.default_rng(3342)
    dur = 24.0
    n = int(fs * dur)
    t = np.arange(n, dtype=np.float64) / fs
    base_l = np.sin(2.0 * np.pi * 440.0 * t) * 0.6 + np.sin(2.0 * np.pi * 110.0 * t) * 0.4
    base_r = np.sin(2.0 * np.pi * 442.0 * t) * 0.6 + np.cos(2.0 * np.pi * 110.0 * t) * 0.4
    carrier = np.column_stack([base_l, base_r])

    env = np.empty(n, dtype=np.float64)
    s1, s2, s3 = int(4.0 * fs), int(12.0 * fs), int(16.0 * fs)
    env[:s1] = 0.0005
    env[s1:s2] = 0.030
    env[s2:s3] = 0.095
    env[s3:] = 0.480
    fade = int(0.15 * fs)
    kernel = np.ones(fade, dtype=np.float64) / fade
    env = np.convolve(env, kernel, mode="same")
    noise_floor = rng.standard_normal((n, 2)) * 1e-4
    return carrier * env[:, None] + noise_floor


def _assert_clean_audio(path: Path) -> np.ndarray:
    y, _ = sf.read(str(path), dtype="float64", always_2d=True)
    assert y.size > 0, f"Empty output: {path}"
    assert np.all(np.isfinite(y)), f"Non-finite samples (NaN/Inf) in {path}"
    assert float(np.max(np.abs(y))) <= 1.0001, f"Hard digital clip in {path}"
    return y


def run_tests() -> None:
    print("=== LoudGuard Synthetic DSP Verification Suite ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        for fs in (44100, 48000):
            t_cal = np.arange(fs * 4, dtype=np.float64) / fs
            sine_cal = np.sin(2.0 * np.pi * 997.0 * t_cal)
            cal_res = dsp_meter.analyze_array(sine_cal, fs)
            assert abs(cal_res.integrated - (-3.01)) <= 0.05, f"997Hz calibration drift at {fs}Hz: {cal_res.integrated}"

            sur = np.zeros((fs * 4, 6), dtype=np.float64)
            sur[:, 0] = 0.1 * sine_cal
            sur[:, 3] = 0.9 * sine_cal
            sur[:, 4] = 0.1 * sine_cal
            sur_res = dsp_meter.analyze_array(sur, fs)
            assert np.isfinite(sur_res.integrated), "5.1 metering failed"

            p1_in = tmp_dir / f"case1_quiet_{fs}.wav"
            p1_out = tmp_dir / f"case1_quiet_{fs}_norm.wav"
            sf.write(str(p1_in), _gen_quiet_tone(fs), fs, subtype="PCM_24")
            r1 = dsp_corrector.process_file(p1_in, p1_out, target_lufs=-16.0, target_tp=-1.0)
            _assert_clean_audio(p1_out)
            assert r1.passed, f"Case 1 VRFY failed at {fs}Hz"
            assert r1.mode == "LINEAR", f"Expected LINEAR mode, got {r1.mode}"
            assert abs(r1.vrfy.integrated - (-16.0)) <= 0.1, f"Case 1 LUFS err: {r1.vrfy.integrated}"
            assert r1.vrfy.true_peak <= -1.0, f"Case 1 TP exceeded: {r1.vrfy.true_peak}"
            print(
                f"[PASS] {fs}Hz Case 1 (Linear)        | In={r1.anld.integrated:6.2f} -> Out={r1.vrfy.integrated:6.2f} LUFS | "
                f"TP={r1.vrfy.true_peak:6.2f} dBTP | Mode={r1.mode}"
            )

            p2_in = tmp_dir / f"case2_drums_{fs}.wav"
            p2_out = tmp_dir / f"case2_drums_{fs}_norm.wav"
            sf.write(str(p2_in), _gen_dynamic_drums_and_sub(fs), fs, subtype="PCM_16")
            r2 = dsp_corrector.process_file(p2_in, p2_out, target_lufs=-14.0, target_tp=-1.0)
            _assert_clean_audio(p2_out)
            assert r2.passed, f"Case 2 VRFY failed at {fs}Hz"
            assert r2.mode == "LIMITER", f"Expected LIMITER mode, got {r2.mode}"
            assert r2.max_gr_db > 1.0, f"Expected active TP limiting, got GR={r2.max_gr_db}"
            assert abs(r2.vrfy.integrated - (-14.0)) <= 0.1, f"Case 2 LUFS err: {r2.vrfy.integrated}"
            assert r2.vrfy.true_peak <= -1.0, f"Case 2 TP exceeded: {r2.vrfy.true_peak}"
            print(
                f"[PASS] {fs}Hz Case 2 (TP Limiter)    | In={r2.anld.integrated:6.2f} -> Out={r2.vrfy.integrated:6.2f} LUFS | "
                f"TP={r2.vrfy.true_peak:6.2f} dBTP | GR=-{r2.max_gr_db:4.2f} dB | Mode={r2.mode}"
            )

            p3_in = tmp_dir / f"case3_widelra_{fs}.wav"
            p3_out = tmp_dir / f"case3_widelra_{fs}_norm.wav"
            sf.write(str(p3_in), _gen_wide_lra(fs), fs, subtype="PCM_24")
            r3 = dsp_corrector.process_file(
                p3_in, p3_out, target_lufs=-16.0, target_tp=-1.0, max_lra=7.0, max_st=-13.0
            )
            y3 = _assert_clean_audio(p3_out)
            assert r3.passed, f"Case 3 VRFY failed at {fs}Hz"
            assert r3.mode == "MACRO+LIMITER", f"Expected MACRO+LIMITER mode, got {r3.mode}"
            assert r3.anld.lra > 12.0, f"Synthetic LRA should start wide, got {r3.anld.lra}"
            assert r3.vrfy.lra <= 7.0, f"Case 3 LRA guard exceeded: {r3.vrfy.lra} > 7.0"
            assert abs(r3.vrfy.integrated - (-16.0)) <= 0.1, f"Case 3 LUFS err: {r3.vrfy.integrated}"
            assert r3.vrfy.true_peak <= -1.0, f"Case 3 TP exceeded: {r3.vrfy.true_peak}"
            quiet_rms_in = float(np.sqrt(np.mean(_gen_wide_lra(fs)[: int(2.0 * fs)] ** 2)))
            quiet_rms_out = float(np.sqrt(np.mean(y3[: int(2.0 * fs)] ** 2)))
            assert quiet_rms_out <= quiet_rms_in * 15.0, "Noise floor pumped excessively in quiet intro"
            print(
                f"[PASS] {fs}Hz Case 3 (Macro LRA+TP)  | In={r3.anld.integrated:6.2f} -> Out={r3.vrfy.integrated:6.2f} LUFS | "
                f"TP={r3.vrfy.true_peak:6.2f} dBTP | LRA={r3.anld.lra:5.2f}->{r3.vrfy.lra:4.2f} LU | Mode={r3.mode}"
            )

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    import app as gui_app

    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = gui_app.MainWindow()
    win.graph.grab()
    win.close()
    qapp.quit()
    print("[PASS] Headless PySide6 GUI & QPainter Short-Term Graph smoke test")
    print("=== ALL DSP & GUI VERIFICATION TESTS PASSED (100%) ===")


def run_build() -> None:
    plat = "macos" if sys.platform == "darwin" else ("windows" if sys.platform.startswith("win") else sys.platform)
    dist_dir = Path("dist") / plat
    work_dir = Path("build") / plat
    excludes = [
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebChannel",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtMultimedia",
        "PySide6.QtNetwork",
        "PySide6.QtSql",
        "tkinter",
    ]
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        "LoudGuard",
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append("app.py")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoudGuard test & PyInstaller builder")
    parser.add_argument("--test", action="store_true", help="Run synthetic DSP verification suite")
    parser.add_argument("--build", action="store_true", help="Build standalone LoudGuard app via PyInstaller")
    args = parser.parse_args()
    if not (args.test or args.build):
        parser.error("Specify --test and/or --build")
    if args.test:
        run_tests()
    if args.build:
        run_build()


if __name__ == "__main__":
    main()
