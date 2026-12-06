#!/usr/bin/env python3
"""
Step 2: Generate synchronized English subtitles (.srt and styled .ass)
from actual speech word timings.
Styling:
- Modern bold typography (Montserrat Bold)
- White primary text
- Orange emphasis (#FF8C00) for key thematic words
- Subtle black outline & drop shadow
- Max 2 lines at a time
- Mobile-safe Reels positioning
- Smooth fade animation
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DELIV = ROOT / "deliverables"
DELIV.mkdir(parents=True, exist_ok=True)

# Key documentary words/phrases to highlight in cinematic orange
EMPHASIS_WORDS = {
    "2035",
    "unrecognizable",
    "artificial",
    "intelligence",
    "hospitals",
    "diseases",
    "lives",
    "intelligent",
    "autonomous",
    "vehicles",
    "personalized",
    "unique",
    "abilities",
    "creativity",
    "innovation",
    "powerful",
    "humanity",
    "future",
    "building",
}


def fmt_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h = ms // 3_600_000
    ms %= 3_600_000
    m = ms // 60_000
    ms %= 60_000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_ass_time(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    h = cs // 360_000
    cs %= 360_000
    m = cs // 6_000
    cs %= 6_000
    s = cs // 100
    cs %= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def clean_token(w: str) -> str:
    return re.sub(r"[^a-zA-Z0-9']", "", w).lower()


def chunk_segment_words(seg: dict) -> list[dict]:
    """
    Split a segment's actual timed words into clean 1-to-2-line subtitle cues
    (at most ~42 chars per cue, split evenly onto 2 lines if > 22 chars).
    """
    words = seg.get("words", [])
    if not words:
        # Fallback if WordBoundary was empty for a tiny segment
        tokens = seg["text"].split()
        dur = max(seg["end"] - seg["start"], 0.5)
        step = dur / max(len(tokens), 1)
        words = [
            {
                "word": tok,
                "start": seg["start"] + i * step,
                "end": seg["start"] + (i + 1) * step,
            }
            for i, tok in enumerate(tokens)
        ]

    # Re-attach punctuation from seg["text"] onto words when edge-tts strips trailing punctuation
    raw_tokens = seg["text"].split()
    if len(raw_tokens) == len(words):
        for w, rt in zip(words, raw_tokens):
            w["display"] = rt
    else:
        for w in words:
            w["display"] = w["word"]
        if words and seg["text"].strip()[-1] in ".?!" and not words[-1]["display"].endswith((".", "?", "!")):
            words[-1]["display"] += seg["text"].strip()[-1]

    cues = []
    cur = []
    cur_chars = 0

    for w in words:
        disp = w["display"]
        add_len = len(disp) + (1 if cur else 0)
        # Break cue on natural punctuation or when approaching 42 chars / 7 words
        if cur and (cur_chars + add_len > 42 or len(cur) >= 7):
            cues.append(cur)
            cur = [w]
            cur_chars = len(disp)
        else:
            cur.append(w)
            cur_chars += add_len
            if disp.endswith((",", ".", "?", "!")):
                if cur_chars >= 18 or disp.endswith((".", "?", "!")):
                    cues.append(cur)
                    cur = []
                    cur_chars = 0

    if cur:
        # Avoid tiny 1-word orphan cue if previous cue can absorb it cleanly
        if len(cur) == 1 and cues and sum(len(x["display"]) + 1 for x in cues[-1]) + len(cur[0]["display"]) <= 48:
            cues[-1].extend(cur)
        else:
            cues.append(cur)

    out = []
    for idx, group in enumerate(cues):
        start = group[0]["start"]
        end = group[-1]["end"] + 0.18
        if idx + 1 < len(cues):
            next_start = cues[idx + 1][0]["start"]
            end = min(end, next_start - 0.03)
        end = min(end, 59.80)
        out.append({"start": start, "end": max(end, start + 0.45), "words": group})
    return out


def balance_two_lines(words: list[dict]) -> list[list[dict]]:
    full = " ".join(w["display"] for w in words)
    if len(full) <= 22 or len(words) <= 2:
        return [words]

    best_split = 1
    best_diff = 10_000
    for i in range(1, len(words)):
        l1 = " ".join(w["display"] for w in words[:i])
        l2 = " ".join(w["display"] for w in words[i:])
        diff = abs(len(l1) - len(l2))
        if diff < best_diff:
            best_diff = diff
            best_split = i
    return [words[:best_split], words[best_split:]]


def format_ass_line(line_words: list[dict]) -> str:
    parts = []
    for w in line_words:
        disp = w["display"]
        key = clean_token(disp)
        if key in EMPHASIS_WORDS:
            # Orange #FF8C00 in ASS (&HBBGGRR&) -> &H008CFF&
            parts.append(r"{\c&H008CFF&}" + disp + r"{\c&HFFFFFF&}")
        else:
            parts.append(disp)
    return " ".join(parts)


def main():
    manifest = json.loads((BUILD / "word_timings.json").read_text(encoding="utf-8"))
    all_cues = []
    for seg in manifest["segments"]:
        all_cues.extend(chunk_segment_words(seg))

    # Ensure strictly monotonic non-overlapping cues
    for i in range(len(all_cues) - 1):
        if all_cues[i]["end"] >= all_cues[i + 1]["start"]:
            all_cues[i]["end"] = max(all_cues[i]["start"] + 0.3, all_cues[i + 1]["start"] - 0.04)

    # 1. Write SRT
    srt_lines = []
    for idx, cue in enumerate(all_cues, start=1):
        lines = balance_two_lines(cue["words"])
        text = "\n".join(" ".join(w["display"] for w in ln) for ln in lines)
        srt_lines.append(
            f"{idx}\n{fmt_srt_time(cue['start'])} --> {fmt_srt_time(cue['end'])}\n{text}\n"
        )
    srt_path = DELIV / "SAN_Digital_The_World_2035_Subtitles.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # 2. Write ASS (1080x1920 mobile-safe Reels layout)
    # Alignment=2 (bottom-center), MarginV=370 puts subtitles cleanly above Reels UI bar
    # MarginL=90, MarginR=135 keeps clear of right-side engagement buttons
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Montserrat,62,&H00FFFFFF,&H00008CFF,&H00101010,&H88000000,-1,0,0,0,100,100,1.2,0,1,3.0,3.5,2,90,135,370,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ass_events = []
    for cue in all_cues:
        lines = balance_two_lines(cue["words"])
        ass_text = r"\N".join(format_ass_line(ln) for ln in lines)
        # Smooth subtle fade-in/out
        styled = r"{\fad(120,100)}" + ass_text
        ass_events.append(
            f"Dialogue: 0,{fmt_ass_time(cue['start'])},{fmt_ass_time(cue['end'])},Default,,0,0,0,,{styled}"
        )

    ass_path = BUILD / "subtitles.ass"
    ass_path.write_text(ass_header + "\n".join(ass_events) + "\n", encoding="utf-8")

    print(f"Generated {len(all_cues)} subtitle cues -> {srt_path} & {ass_path}")


if __name__ == "__main__":
    main()
