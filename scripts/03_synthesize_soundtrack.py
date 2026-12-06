#!/usr/bin/env python3
"""
Step 3: Synthesize a 100% original, progressive 60-second stereo cinematic
documentary score + futuristic sound design, then mix with mastered narration
using automatic sidechain ducking and broadcast loudness mastering (-14 LUFS, <= -1 dBTP).
"""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

SR = 48000
DURATION = 60.0
N = int(SR * DURATION)


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def make_reverb_ir(rt60: float = 2.4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2035)
    ir_len = int(SR * rt60)
    t = np.linspace(0.0, rt60, ir_len, dtype=np.float32)
    decay = np.exp(-6.9 * t / rt60)
    ir_l = rng.standard_normal(ir_len).astype(np.float32) * decay
    ir_r = rng.standard_normal(ir_len).astype(np.float32) * decay
    # Warm low-pass on reverb tail
    sos = butter(2, 3200.0, btype="low", fs=SR, output="sos")
    ir_l = sosfilt(sos, ir_l)
    ir_r = sosfilt(sos, ir_r)
    # Normalize
    scale = 1.0 / (np.sqrt(np.sum(ir_l**2)) + 1e-8)
    return ir_l * scale, ir_r * scale


def render_pad_chord(
    chord_midi: list[int],
    start_s: float,
    end_s: float,
    gain: float,
    brightness: float = 1400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lush detuned multi-voice orchestral/analog string pad."""
    i0 = int(start_s * SR)
    i1 = min(N, int(end_s * SR))
    length = i1 - i0
    if length <= 0:
        return np.zeros(N, dtype=np.float32), np.zeros(N, dtype=np.float32)

    t = np.arange(length, dtype=np.float32) / SR
    # Smooth attack/release envelope
    atk = min(1.8, (end_s - start_s) * 0.35)
    rel = min(2.0, (end_s - start_s) * 0.35)
    env = np.ones(length, dtype=np.float32)
    n_atk = int(atk * SR)
    n_rel = int(rel * SR)
    if n_atk > 0:
        env[:n_atk] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, n_atk, dtype=np.float32))
    if n_rel > 0:
        env[-n_rel:] = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0, 1, n_rel, dtype=np.float32))

    sig_l = np.zeros(length, dtype=np.float32)
    sig_r = np.zeros(length, dtype=np.float32)
    detunes = [-0.14, -0.06, 0.0, 0.06, 0.14]

    for note in chord_midi:
        base_f = midi_to_hz(note)
        for idx, dt in enumerate(detunes):
            f = base_f * (2.0 ** (dt / 12.0))
            vib = 1.0 + 0.0022 * np.sin(2.0 * np.pi * (0.35 + 0.07 * idx) * t + idx)
            phase = 2.0 * np.pi * np.cumsum(f * vib) / SR
            # Warm string harmonic blend (fundamental + soft 2nd + subtle 3rd)
            wave = (
                0.62 * np.sin(phase)
                + 0.24 * np.sin(2.0 * phase + 0.3)
                + 0.10 * np.sin(3.0 * phase + 0.7)
                + 0.04 * np.sin(4.0 * phase)
            )
            pan = (idx / (len(detunes) - 1))  # 0..1
            sig_l += wave * (1.0 - 0.45 * pan)
            sig_r += wave * (0.55 + 0.45 * pan)

    sig_l *= env * (gain / (len(chord_midi) * len(detunes)))
    sig_r *= env * (gain / (len(chord_midi) * len(detunes)))

    sos = butter(3, brightness, btype="low", fs=SR, output="sos")
    sig_l = sosfilt(sos, sig_l).astype(np.float32)
    sig_r = sosfilt(sos, sig_r).astype(np.float32)

    out_l = np.zeros(N, dtype=np.float32)
    out_r = np.zeros(N, dtype=np.float32)
    out_l[i0:i1] = sig_l
    out_r[i0:i1] = sig_r
    return out_l, out_r


def add_sub_bass(out_l: np.ndarray, out_r: np.ndarray, note_midi: int, start_s: float, end_s: float, gain: float):
    i0 = int(start_s * SR)
    i1 = min(N, int(end_s * SR))
    length = i1 - i0
    if length <= 0:
        return
    t = np.arange(length, dtype=np.float32) / SR
    f = midi_to_hz(note_midi)
    # Slow breathing cinematic pulse
    pulse = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.5 * t)
    wave = (0.82 * np.sin(2.0 * np.pi * f * t) + 0.18 * np.sin(4.0 * np.pi * f * t)) * pulse
    fade = min(int(0.6 * SR), length // 3)
    env = np.ones(length, dtype=np.float32)
    env[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
    env[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
    sub = wave * env * gain
    out_l[i0:i1] += sub
    out_r[i0:i1] += sub


def add_cinematic_boom(out_l: np.ndarray, out_r: np.ndarray, hit_s: float, gain: float = 0.24):
    dur = 2.2
    i0 = int(hit_s * SR)
    i1 = min(N, int((hit_s + dur) * SR))
    length = i1 - i0
    if length <= 0:
        return
    t = np.arange(length, dtype=np.float32) / SR
    # Pitch drop from 95Hz -> 36Hz
    f = 36.0 + 59.0 * np.exp(-t * 5.5)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    env = np.exp(-t * 2.1) * (1.0 - np.exp(-t * 90.0))
    boom = np.sin(phase) * env * gain
    out_l[i0:i1] += boom
    out_r[i0:i1] += boom


def add_transition_whoosh(out_l: np.ndarray, out_r: np.ndarray, center_s: float, gain: float = 0.08):
    dur = 1.6
    start_s = max(0.0, center_s - 0.95)
    i0 = int(start_s * SR)
    i1 = min(N, int((start_s + dur) * SR))
    length = i1 - i0
    if length <= 0:
        return
    rng = np.random.default_rng(int(center_s * 100) + 7)
    noise = rng.standard_normal(length).astype(np.float32)
    t = np.linspace(0.0, 1.0, length, dtype=np.float32)
    env = np.sin(np.pi * t) ** 2.2
    sos = butter(3, [180.0, 1600.0], btype="band", fs=SR, output="sos")
    band = sosfilt(sos, noise).astype(np.float32) * env * gain
    # Subtle stereo sweep left->right
    out_l[i0:i1] += band * (1.0 - 0.45 * t)
    out_r[i0:i1] += band * (0.55 + 0.45 * t)


def add_futuristic_arpeggio(out_l: np.ndarray, out_r: np.ndarray, start_s: float, end_s: float, notes: list[int], gain: float):
    step = 0.25  # 120 BPM 8th-note gentle crystalline pulse
    t_cur = start_s
    idx = 0
    while t_cur < end_s - 0.15:
        i0 = int(t_cur * SR)
        dur = 0.55
        i1 = min(N, int((t_cur + dur) * SR))
        length = i1 - i0
        if length > 0:
            t = np.arange(length, dtype=np.float32) / SR
            f = midi_to_hz(notes[idx % len(notes)])
            env = np.exp(-t * 6.5) * (1.0 - np.exp(-t * 240.0))
            pluck = (0.7 * np.sin(2.0 * np.pi * f * t) + 0.3 * np.sin(4.0 * np.pi * f * t)) * env * gain
            pan = 0.3 + 0.4 * ((idx % 4) / 3.0)
            out_l[i0:i1] += pluck * (1.0 - pan)
            out_r[i0:i1] += pluck * pan
        t_cur += step
        idx += 1


def write_wav_stereo(path: Path, left: np.ndarray, right: np.ndarray):
    # Prevent clipping with gentle soft-clip
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    if peak > 0.88:
        left = left * (0.88 / peak)
        right = right * (0.88 / peak)
    interleaved = np.empty((N, 2), dtype=np.int16)
    interleaved[:, 0] = np.clip(left * 32767.0, -32767, 32767).astype(np.int16)
    interleaved[:, 1] = np.clip(right * 32767.0, -32767, 32767).astype(np.int16)

    raw_path = path.with_suffix(".raw")
    interleaved.tofile(raw_path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(SR),
            "-ac",
            "2",
            "-i",
            str(raw_path),
            "-c:a",
            "pcm_s24le",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_path.unlink(missing_ok=True)


def synthesize_score() -> Path:
    dry_l = np.zeros(N, dtype=np.float32)
    dry_r = np.zeros(N, dtype=np.float32)
    wet_l = np.zeros(N, dtype=np.float32)
    wet_r = np.zeros(N, dtype=np.float32)

    # Progressive harmonic arc across all 7 scenes:
    # Scenes 1-5: Wonder & futuristic momentum (D minor / F / C / Bb / G minor)
    # Scene 6: Emotional human turn -> warm sunrise (Bb maj7 -> C add9 -> D major)
    # Scene 7: Inspiring resolution (D major -> A/C# -> D major radiant swell)
    chords = [
        # Scene 1: Atmospheric Hook (0-7s)
        ([50, 57, 62, 65, 69], 0.0, 7.6, 0.34, 1200.0, 38),
        # Scene 2: Healthcare (7-16s)
        ([46, 53, 58, 62, 69], 6.8, 12.0, 0.32, 1350.0, 34),
        ([48, 55, 60, 64, 67], 11.2, 16.6, 0.34, 1450.0, 36),
        # Scene 3: Transportation (16-25s)
        ([50, 57, 62, 65, 72], 15.8, 21.0, 0.36, 1600.0, 38),
        ([53, 60, 65, 69, 72], 20.2, 25.6, 0.36, 1650.0, 41),
        # Scene 4: Education (25-34s)
        ([46, 53, 58, 62, 69], 24.8, 30.0, 0.35, 1700.0, 34),
        ([48, 55, 60, 64, 71], 29.2, 34.6, 0.37, 1750.0, 36),
        # Scene 5: Business & Innovation (34-44s)
        ([50, 57, 62, 65, 69], 33.8, 39.2, 0.38, 1850.0, 38),
        ([45, 52, 57, 60, 67], 38.4, 44.5, 0.38, 1750.0, 33),
        # Scene 6: Humanity — Warm Emotional Shift (44-55s)
        ([46, 53, 58, 62, 69], 43.8, 49.6, 0.42, 2000.0, 34),
        ([48, 55, 60, 64, 72], 48.8, 55.2, 0.46, 2300.0, 36),
        # Scene 7: Final Sunrise Message — Uplifting D Major Resolution (55-60s)
        ([50, 57, 62, 66, 69, 74], 54.4, 60.0, 0.52, 2800.0, 38),
    ]

    for notes, s0, s1, g, br, bass in chords:
        pl, pr = render_pad_chord(notes, s0, s1, g, br)
        wet_l += pl
        wet_r += pr
        add_sub_bass(dry_l, dry_r, bass, s0, s1, gain=0.14 if s0 < 44 else 0.17)

    # Subtle futuristic crystalline arpeggio during tech scenes (Scenes 2-5)
    add_futuristic_arpeggio(wet_l, wet_r, 7.5, 15.8, [69, 74, 77, 81, 74, 77], 0.045)
    add_futuristic_arpeggio(wet_l, wet_r, 16.5, 24.8, [72, 76, 79, 84, 79, 76], 0.050)
    add_futuristic_arpeggio(wet_l, wet_r, 25.5, 33.8, [69, 74, 77, 81, 86, 81], 0.045)
    add_futuristic_arpeggio(wet_l, wet_r, 34.5, 43.5, [69, 72, 76, 81, 76, 72], 0.052)

    # Gentle atmospheric air bed throughout
    rng = np.random.default_rng(42)
    air = rng.standard_normal(N).astype(np.float32)
    sos_air = butter(2, [120.0, 750.0], btype="band", fs=SR, output="sos")
    air_bed = sosfilt(sos_air, air).astype(np.float32) * 0.015
    dry_l += air_bed
    dry_r += np.roll(air_bed, 900)

    # Cinematic booms and smooth scene transition whooshes
    add_cinematic_boom(dry_l, dry_r, 0.05, gain=0.26)
    for t_cut in [7.0, 16.0, 25.0, 34.0]:
        add_transition_whoosh(wet_l, wet_r, t_cut, gain=0.065)
        add_cinematic_boom(dry_l, dry_r, t_cut, gain=0.16)

    # Emotional swell into Humanity & Finale
    add_transition_whoosh(wet_l, wet_r, 44.0, gain=0.08)
    add_cinematic_boom(dry_l, dry_r, 44.0, gain=0.22)
    add_transition_whoosh(wet_l, wet_r, 55.0, gain=0.09)
    add_cinematic_boom(dry_l, dry_r, 55.0, gain=0.26)

    # Apply lush stereo hall reverb to pads/arps/whooshes
    ir_l, ir_r = make_reverb_ir(2.2)
    rev_l = fftconvolve(wet_l, ir_l, mode="full")[:N]
    rev_r = fftconvolve(wet_r, ir_r, mode="full")[:N]

    mix_l = dry_l + 0.65 * wet_l + 0.55 * rev_l
    mix_r = dry_r + 0.65 * wet_r + 0.55 * rev_r

    # Clean fade-in (0.3s) and controlled fade-out (1.2s at the end)
    fin = int(0.3 * SR)
    fout = int(1.2 * SR)
    mix_l[:fin] *= np.linspace(0.0, 1.0, fin, dtype=np.float32)
    mix_r[:fin] *= np.linspace(0.0, 1.0, fin, dtype=np.float32)
    mix_l[-fout:] *= np.linspace(1.0, 0.0, fout, dtype=np.float32)
    mix_r[-fout:] *= np.linspace(1.0, 0.0, fout, dtype=np.float32)

    score_path = BUILD / "soundtrack_60s.wav"
    write_wav_stereo(score_path, mix_l, mix_r)
    print(f"Original cinematic soundtrack synthesized -> {score_path}")
    return score_path


def mix_and_master(score_path: Path):
    narration_path = BUILD / "narration_master.wav"
    pre_master = BUILD / "audio_pre_master.wav"
    final_audio = BUILD / "audio_final_master.wav"

    # Sidechain ducking: music automatically ducks cleanly under narration
    # Narration stays prominent (+0dB), music sits at -11dB bed and ducks further when voice is active
    filter_complex = (
        "[0:a]asplit=2[vo_main][vo_sc];"
        "[1:a]volume=0.34[mus];"
        "[mus][vo_sc]sidechaincompress=threshold=0.025:ratio=5.5:attack=35:release=380:makeup=1.0[mus_ducked];"
        "[vo_main][mus_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        f"atrim=0:{DURATION:.3f},asetpts=PTS-STARTPTS[mix]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(narration_path),
            "-i",
            str(score_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[mix]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(pre_master),
        ],
        check=True,
    )

    # Two-pass EBU R128 loudness normalization to exact -14.0 LUFS & max -1.5 dBTP (headroom for AAC)
    pass1 = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(pre_master),
            "-af",
            "loudnorm=I=-14.0:TP=-1.5:LRA=7:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stderr = pass1.stderr
    json_start = stderr.rfind("{")
    json_end = stderr.rfind("}") + 1
    stats = json.loads(stderr[json_start:json_end])

    ln_filter = (
        f"loudnorm=I=-14.0:TP=-1.5:LRA=7:linear=true:"
        f"measured_I={stats['input_i']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']},"
        f"alimiter=limit=0.84:level=disabled:attack=3:release=40,"
        f"atrim=0:{DURATION:.3f},asetpts=PTS-STARTPTS"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(pre_master),
            "-af",
            ln_filter,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(final_audio),
        ],
        check=True,
    )
    print(f"Mastered audio (-14 LUFS, <= -1 dBTP) -> {final_audio}")


if __name__ == "__main__":
    score = synthesize_score()
    mix_and_master(score)
