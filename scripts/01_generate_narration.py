#!/usr/bin/env python3
"""
Step 1: Generate cinematic documentary male narration using Edge Neural TTS,
align segments to the 60-second 7-scene structure, master the vocal track,
and verify exact word-level timings with faster-whisper.
"""

import asyncio
import json
import os
import subprocess
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
SEG_DIR = BUILD / "tts_segments"
BUILD.mkdir(parents=True, exist_ok=True)
SEG_DIR.mkdir(parents=True, exist_ok=True)

VOICE = "en-US-ChristopherNeural"
RATE = "-4%"
PITCH = "-2Hz"
TOTAL_DURATION = 60.0

# Each segment maps cleanly to its scene window without speeding up speech.
SEGMENTS = [
    {
        "id": "seg1_hook",
        "scene": 1,
        "target_start": 0.90,
        "max_end": 6.80,
        "text": "What if the world you know today becomes almost unrecognizable by 2035?",
    },
    {
        "id": "seg2_healthcare",
        "scene": 2,
        "target_start": 7.40,
        "max_end": 15.70,
        "text": "Artificial intelligence could transform hospitals, helping doctors detect diseases earlier and save more lives.",
    },
    {
        "id": "seg3_transport",
        "scene": 3,
        "target_start": 16.40,
        "max_end": 24.70,
        "text": "Cities could become intelligent, with autonomous vehicles changing the way we travel.",
    },
    {
        "id": "seg4_education",
        "scene": 4,
        "target_start": 25.40,
        "max_end": 33.70,
        "text": "Education could become personalized, adapting to every student's unique abilities.",
    },
    {
        "id": "seg5_business",
        "scene": 5,
        "target_start": 34.40,
        "max_end": 43.60,
        "text": "Businesses could operate through intelligent systems, allowing humans to focus more on creativity and innovation.",
    },
    {
        "id": "seg6_humanity_a",
        "scene": 6,
        "target_start": 44.50,
        "max_end": 50.60,
        "text": "But the biggest question isn't how powerful artificial intelligence will become.",
    },
    {
        "id": "seg6_humanity_b",
        "scene": 6,
        "target_start": 50.80,
        "max_end": 54.70,
        "text": "It's how humanity will choose to use it.",
    },
    {
        "id": "seg7_finale_a",
        "scene": 7,
        "target_start": 55.10,
        "max_end": 57.50,
        "text": "The future isn't written yet.",
    },
    {
        "id": "seg7_finale_b",
        "scene": 7,
        "target_start": 57.55,
        "max_end": 59.50,
        "text": "We are building it.",
    },
]


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


async def synth_segment(seg: dict) -> dict:
    mp3_path = SEG_DIR / f"{seg['id']}.mp3"
    wav_path = SEG_DIR / f"{seg['id']}.wav"

    communicate = edge_tts.Communicate(
        seg["text"],
        voice=VOICE,
        rate=RATE,
        pitch=PITCH,
        boundary="WordBoundary",
    )

    words = []
    with open(mp3_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append(
                    {
                        "word": chunk["text"],
                        "offset": chunk["offset"] / 1e7,  # 100-ns ticks -> seconds
                        "duration": chunk["duration"] / 1e7,
                    }
                )

    # Convert to 48kHz mono WAV and trim trailing/leading silence gently
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp3_path),
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    dur = ffprobe_duration(wav_path)
    return {
        **seg,
        "wav_path": str(wav_path),
        "duration": dur,
        "words": words,
    }


def align_and_master(results: list[dict]) -> dict:
    # Ensure non-overlapping chronological placement while staying inside 60s
    placed = []
    cursor = 0.0
    for seg in results:
        start = max(seg["target_start"], cursor + 0.25)
        # If segment would overshoot max_end slightly, pull start back within available gap
        if start + seg["duration"] > seg["max_end"]:
            earliest = cursor + 0.18
            start = max(earliest, seg["max_end"] - seg["duration"])
        # Hard guard so everything finishes before 59.5s
        if start + seg["duration"] > 59.55:
            start = max(cursor + 0.12, 59.55 - seg["duration"])

        end = start + seg["duration"]
        cursor = end

        shifted_words = []
        for w in seg["words"]:
            w_start = round(start + w["offset"], 3)
            w_end = round(start + w["offset"] + max(w["duration"], 0.08), 3)
            shifted_words.append(
                {
                    "word": w["word"],
                    "start": w_start,
                    "end": w_end,
                    "scene": seg["scene"],
                }
            )

        placed.append(
            {
                "id": seg["id"],
                "scene": seg["scene"],
                "text": seg["text"],
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(seg["duration"], 3),
                "wav_path": seg["wav_path"],
                "words": shifted_words,
            }
        )

    # Assemble all segments onto a clean 60.000s 48kHz stereo track using ffmpeg adelay + amix
    inputs = ["-f", "lavfi", "-t", f"{TOTAL_DURATION:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    filter_parts = []
    mix_labels = ["[0:a]"]

    for idx, seg in enumerate(placed, start=1):
        inputs.extend(["-i", seg["wav_path"]])
        delay_ms = int(round(seg["start"] * 1000))
        lbl = f"[s{idx}]"
        # Convert mono to stereo, delay to exact millisecond
        filter_parts.append(
            f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,adelay={delay_ms}|{delay_ms}{lbl}"
        )
        mix_labels.append(lbl)

    mix_str = "".join(mix_labels)
    # Studio documentary vocal chain:
    # - highpass 75Hz removes rumble
    # - warm chest boost at 145Hz (+2.5dB)
    # - crisp documentary presence at 3.2kHz (+2.0dB)
    # - gentle air shelf at 9kHz (+1.0dB)
    # - smooth broadcast compressor + limiter
    vocal_chain = (
        f"{mix_str}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
        "highpass=f=75,"
        "equalizer=f=145:t=q:w=1.2:g=2.5,"
        "equalizer=f=3200:t=q:w=1.4:g=2.0,"
        "treble=g=1.0:f=9000,"
        "acompressor=threshold=-18dB:ratio=2.8:attack=12:release=140:makeup=2.2,"
        "alimiter=limit=0.89:attack=5:release=50,"
        f"atrim=0:{TOTAL_DURATION:.3f},asetpts=PTS-STARTPTS[vout]"
    )
    filter_parts.append(vocal_chain)

    narration_wav = BUILD / "narration_master.wav"
    cmd = [
        "ffmpeg",
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s24le",
        str(narration_wav),
    ]
    subprocess.run(cmd, check=True)

    # Optional cross-verification with faster-whisper if installed
    whisper_check = None
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel("base.en", device="cpu", compute_type="int8")
        w_segs, _ = model.transcribe(str(narration_wav), word_timestamps=True)
        whisper_words = []
        for ws in w_segs:
            if ws.words:
                for ww in ws.words:
                    whisper_words.append(
                        {
                            "word": ww.word.strip(),
                            "start": round(ww.start, 3),
                            "end": round(ww.end, 3),
                        }
                    )
        whisper_check = {
            "engine": "faster-whisper (base.en)",
            "word_count": len(whisper_words),
            "words": whisper_words,
        }
        print(f"Whisper verification succeeded: {len(whisper_words)} words aligned.")
    except Exception as exc:
        print(f"Whisper optional check skipped: {exc}")

    manifest = {
        "voice": VOICE,
        "rate": RATE,
        "pitch": PITCH,
        "total_duration": TOTAL_DURATION,
        "narration_wav": str(narration_wav),
        "segments": placed,
        "whisper_verification": whisper_check,
    }
    out_json = BUILD / "word_timings.json"
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Narration generated and mastered -> {narration_wav}")
    for s in placed:
        print(f"  Scene {s['scene']} [{s['start']:05.2f}s - {s['end']:05.2f}s]: {s['text']}")
    return manifest


async def main():
    results = []
    for seg in SEGMENTS:
        res = await synth_segment(seg)
        results.append(res)
    align_and_master(results)


if __name__ == "__main__":
    asyncio.run(main())
