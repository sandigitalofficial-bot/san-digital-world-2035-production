#!/usr/bin/env python3
"""
Step 4: Render the 60.00-second 1080x1920 @ 30fps cinematic documentary video
remotely on GitHub Actions.

Features:
- Real monocular depth estimation (Depth-Anything-V2-Small via ONNX/Transformers)
  with smooth geometric depth fallback -> genuine 2.5D 3D-parallax camera motion!
- Tailored per-shot cinematography (aerial push-in, lateral dolly, subtle orbital drift,
  crane reveal) with overscan so zero edge tearing or black borders ever appear.
- Atmospheric particles (soft depth-layered bokeh dust/light motes), subtle volumetric
  sunbeam/light leaks, fine 35mm film grain, and unified cinematic color grading.
- Emotional lighting arc: cool futuristic twilight (Scenes 1-5) -> warm golden sunrise
  (Scenes 6-7).
- Crisp high-DPI motion graphics:
  * Scene 1: "THE WORLD IN 2035" opening title reveal
  * Scenes 2-5: subtle minimal documentary chapter indicator
  * Scene 7: "THE FUTURE IS OURS TO BUILD." + elegant "SAN DIGITAL / sandigitalservices.online"
- Smooth cinematic cross-dissolves between shots and scenes.
- Also generates a high-resolution thumbnail (SAN_Digital_The_World_2035_Thumbnail.jpg).
"""

import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PLATES_DIR = ROOT / "assets" / "plates"
BUILD = ROOT / "build"
DELIV = ROOT / "deliverables"
SHOT_CLIPS_DIR = BUILD / "shot_clips"
SHOT_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
DELIV.mkdir(parents=True, exist_ok=True)

W, H = 1080, 1920
FPS = 30
TOTAL_DURATION = 60.0
TOTAL_FRAMES = int(TOTAL_DURATION * FPS)  # 1800 frames

# 14 shots across 7 scenes totaling exact 60.00s (with 0.5s cross-dissolve overlaps handled cleanly)
# Each shot has an exact timeline window [t0, t1] and bespoke camera choreography.
TIMELINE = [
    # Scene 1: The Hook (00:00 - 00:07)
    {"id": "scene1_shot2", "scene": 1, "t0": 0.0, "t1": 3.8, "motion": "crane_up", "warmth": 0.02, "particles": "gold", "chapter": None},
    {"id": "scene1_shot1", "scene": 1, "t0": 3.8, "t1": 7.0, "motion": "aerial_push", "warmth": -0.04, "particles": "cyan", "chapter": None},
    # Scene 2: Healthcare (00:07 - 00:16)
    {"id": "scene2_shot1", "scene": 2, "t0": 7.0, "t1": 11.8, "motion": "dolly_right", "warmth": -0.08, "particles": "cyan", "chapter": "01  //  HEALTHCARE"},
    {"id": "scene2_shot2", "scene": 2, "t0": 11.8, "t1": 16.0, "motion": "slow_push", "warmth": -0.06, "particles": "cyan", "chapter": "01  //  HEALTHCARE"},
    # Scene 3: Transportation (00:16 - 00:25)
    {"id": "scene3_shot1", "scene": 3, "t0": 16.0, "t1": 20.8, "motion": "track_left", "warmth": -0.02, "particles": "cyan", "chapter": "02  //  MOBILITY"},
    {"id": "scene3_shot2", "scene": 3, "t0": 20.8, "t1": 25.0, "motion": "aerial_push", "warmth": 0.00, "particles": "gold", "chapter": "02  //  MOBILITY"},
    # Scene 4: Education (00:25 - 00:34)
    {"id": "scene4_shot1", "scene": 4, "t0": 25.0, "t1": 29.8, "motion": "dolly_left", "warmth": 0.06, "particles": "gold", "chapter": "03  //  EDUCATION"},
    {"id": "scene4_shot2", "scene": 4, "t0": 29.8, "t1": 34.0, "motion": "slow_push", "warmth": 0.08, "particles": "gold", "chapter": "03  //  EDUCATION"},
    # Scene 5: Business (00:34 - 00:44)
    {"id": "scene5_shot1", "scene": 5, "t0": 34.0, "t1": 39.2, "motion": "dolly_right", "warmth": -0.03, "particles": "cyan", "chapter": "04  //  INDUSTRY"},
    {"id": "scene5_shot2", "scene": 5, "t0": 39.2, "t1": 44.0, "motion": "orbit_gentle", "warmth": 0.04, "particles": "gold", "chapter": "04  //  INDUSTRY"},
    # Scene 6: Humanity (00:44 - 00:55)
    {"id": "scene6_shot1", "scene": 6, "t0": 44.0, "t1": 49.8, "motion": "slow_push", "warmth": 0.14, "particles": "sunrise", "chapter": None},
    {"id": "scene6_shot2", "scene": 6, "t0": 49.8, "t1": 55.0, "motion": "orbit_gentle", "warmth": 0.18, "particles": "sunrise", "chapter": None},
    # Scene 7: Final Message (00:55 - 01:00)
    {"id": "scene7_shot1", "scene": 7, "t0": 55.0, "t1": 57.7, "motion": "aerial_pull", "warmth": 0.12, "particles": "sunrise", "chapter": None},
    {"id": "scene7_shot2", "scene": 7, "t0": 57.7, "t1": 60.0, "motion": "crane_up", "warmth": 0.16, "particles": "sunrise", "chapter": None},
]

XFADE_DUR = 0.45  # Smooth cinematic cross-dissolve duration


def find_font(bold: bool = True) -> str:
    candidates = [
        "/usr/local/share/fonts/Montserrat-Bold.ttf" if bold else "/usr/local/share/fonts/Montserrat-Medium.ttf",
        "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def compute_depth_map(img_rgb: np.ndarray, shot_id: str) -> np.ndarray:
    """
    Compute a smooth, normalized [0, 1] depth map (1 = foreground, 0 = background).
    Uses Depth-Anything-V2-Small if available on the runner, else a smooth
    perspective-aware depth field (foreground lower/edges, sky upper/center).
    """
    cache_path = BUILD / "depths" / f"{shot_id}_depth.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path)

    depth = None
    try:
        from transformers import pipeline

        pipe = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=-1,
        )
        pil_img = Image.fromarray(img_rgb).resize((540, 960), Image.Resampling.BILINEAR)
        out = pipe(pil_img)["depth"]
        d = np.array(out, dtype=np.float32)
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_CUBIC)
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)
        # Smooth depth gently so parallax has zero jagged edges
        depth = cv2.GaussianBlur(d, (31, 31), 0)
        print(f"  [DEPTH] Depth-Anything-V2 computed for {shot_id}")
    except Exception as exc:
        print(f"  [DEPTH] Fallback geometric depth for {shot_id}: {exc}")
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        yn = yy / H
        xn = (xx - W * 0.5) / (W * 0.5)
        # Natural camera perspective: bottom & sides closer, upper horizon farther
        depth = np.clip(0.75 * (yn ** 1.25) + 0.25 * (xn ** 2), 0.0, 1.0)
        depth = cv2.GaussianBlur(depth, (51, 51), 0)

    np.save(cache_path, depth.astype(np.float32))
    return depth.astype(np.float32)


def prep_plate(path: Path) -> np.ndarray:
    """Load plate and center-crop/resize cleanly to overscanned 1080x1920."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    target = W / H
    cur = w / h
    if cur > target:
        nw = int(h * target)
        x0 = (w - nw) // 2
        im = im.crop((x0, 0, x0 + nw, h))
    else:
        nh = int(w / target)
        y0 = (h - nh) // 2
        im = im.crop((0, y0, w, y0 + nh))
    im = im.resize((W, H), Image.Resampling.LANCZOS)
    return np.array(im, dtype=np.uint8)


def ease_in_out(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def grade_frame(rgb: np.ndarray, warmth: float, vignette_mask: np.ndarray) -> np.ndarray:
    """Unified cinematic Rec.709 documentary color grade + gentle vignette."""
    f = rgb.astype(np.float32) / 255.0
    # Subtle S-curve film contrast
    f = np.clip(f * 1.04 - 0.02, 0.0, 1.0)
    # Shadow teal / highlight amber split-tone + scene warmth shift
    r = f[:, :, 0]
    g = f[:, :, 1]
    b = f[:, :, 2]

    r = np.clip(r * (1.0 + warmth * 0.45) + warmth * 0.03, 0.0, 1.0)
    g = np.clip(g * (1.0 + warmth * 0.12), 0.0, 1.0)
    b = np.clip(b * (1.0 - warmth * 0.35) + max(0.0, -warmth) * 0.03, 0.0, 1.0)

    out = np.stack([r, g, b], axis=-1)
    out *= vignette_mask[:, :, None]
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def draw_particles(frame: np.ndarray, t: float, mode: str, seed: int) -> np.ndarray:
    """Subtle drifting atmospheric bokeh/light motes for living cinematic depth."""
    rng = np.random.default_rng(seed)
    n_pts = 28
    px0 = rng.uniform(0, W, n_pts)
    py0 = rng.uniform(0, H, n_pts)
    vx = rng.uniform(-14, 14, n_pts)
    vy = rng.uniform(-22, -6, n_pts)
    rad = rng.uniform(2.0, 7.5, n_pts)
    phase = rng.uniform(0, 2 * math.pi, n_pts)

    overlay = np.zeros_like(frame, dtype=np.float32)
    if mode == "cyan":
        color = (140, 225, 255)
    elif mode == "sunrise":
        color = (255, 200, 125)
    else:
        color = (255, 215, 155)

    for i in range(n_pts):
        x = int((px0[i] + vx[i] * t) % W)
        y = int((py0[i] + vy[i] * t) % H)
        alpha = 0.14 + 0.14 * math.sin(t * 1.4 + phase[i])
        r = int(rad[i])
        cv2.circle(overlay, (x, y), r, [c * alpha for c in color], -1, lineType=cv2.LINE_AA)

    overlay = cv2.GaussianBlur(overlay, (15, 15), 0)
    res = np.clip(frame.astype(np.float32) + overlay, 0, 255).astype(np.uint8)
    return res


def apply_title_and_overlays(frame_rgb: np.ndarray, global_t: float, chapter: str | None) -> np.ndarray:
    """Crisp anti-aliased high-DPI typography and subtle documentary UI elements."""
    pil = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    bold_path = find_font(True)
    med_path = find_font(False)

    # 1. Opening Title: Scene 1 (00:00.35 - 00:05.80)
    if 0.35 <= global_t <= 5.80:
        if global_t < 1.15:
            a = ease_in_out((global_t - 0.35) / 0.80)
        elif global_t > 4.95:
            a = ease_in_out((5.80 - global_t) / 0.85)
        else:
            a = 1.0
        alpha = int(255 * a)
        slide_y = int((1.0 - a) * 24)

        # Subtle dark radial scrim behind title for effortless readability
        scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(scrim)
        sd.rectangle([0, 420, W, 860], fill=(6, 12, 22, int(115 * a)))
        scrim = scrim.filter(ImageFilter.GaussianBlur(48))
        pil = Image.alpha_composite(pil, scrim)

        f_eye = ImageFont.truetype(med_path, 28)
        f_title = ImageFont.truetype(bold_path, 86)
        f_sub = ImageFont.truetype(bold_path, 118)

        # Eyebrow
        eye = "A  CINEMATIC  DOCUMENTARY"
        eb = draw.textbbox((0, 0), eye, font=f_eye)
        ew = eb[2] - eb[0]
        draw.text(((W - ew) // 2, 515 + slide_y), eye, font=f_eye, fill=(255, 165, 60, int(alpha * 0.92)))

        # Main Title Line 1
        t1 = "THE WORLD IN"
        b1 = draw.textbbox((0, 0), t1, font=f_title)
        w1 = b1[2] - b1[0]
        draw.text(((W - w1) // 2 + 3, 568 + slide_y + 3), t1, font=f_title, fill=(0, 0, 0, int(alpha * 0.6)))
        draw.text(((W - w1) // 2, 568 + slide_y), t1, font=f_title, fill=(255, 255, 255, alpha))

        # Main Title Line 2: 2035 in radiant white-gold
        t2 = "2035"
        b2 = draw.textbbox((0, 0), t2, font=f_sub)
        w2 = b2[2] - b2[0]
        draw.text(((W - w2) // 2 + 4, 662 + slide_y + 4), t2, font=f_sub, fill=(0, 0, 0, int(alpha * 0.65)))
        draw.text(((W - w2) // 2, 662 + slide_y), t2, font=f_sub, fill=(255, 148, 26, alpha))

        # Expanding minimalist hairline
        line_half = int(210 * a)
        draw.rectangle([W // 2 - line_half, 804 + slide_y, W // 2 + line_half, 808 + slide_y], fill=(255, 148, 26, int(alpha * 0.85)))

    # 2. Subtle documentary chapter micro-tag (Scenes 2-5)
    if chapter:
        # Fade gently at scene boundaries
        scene_starts = {
            "01  //  HEALTHCARE": (7.0, 16.0),
            "02  //  MOBILITY": (16.0, 25.0),
            "03  //  EDUCATION": (25.0, 34.0),
            "04  //  INDUSTRY": (34.0, 44.0),
        }
        s0, s1 = scene_starts[chapter]
        if s0 + 0.35 <= global_t <= s1 - 0.35:
            fa = min(1.0, (global_t - (s0 + 0.35)) / 0.5, ((s1 - 0.35) - global_t) / 0.5)
            alpha = int(215 * fa)
            f_ch = ImageFont.truetype(med_path, 26)
            # Top-left safe zone (below Reels status bar)
            x0, y0 = 76, 175
            draw.rectangle([x0, y0 + 6, x0 + 6, y0 + 30], fill=(255, 140, 0, alpha))
            draw.text((x0 + 22, y0 + 2), chapter, font=f_ch, fill=(240, 245, 252, alpha))

    # 3. Scene 7 Final Message (00:55.15 - 00:58.15)
    if 55.15 <= global_t <= 58.15:
        if global_t < 55.85:
            a = ease_in_out((global_t - 55.15) / 0.70)
        elif global_t > 57.50:
            a = ease_in_out((58.15 - global_t) / 0.65)
        else:
            a = 1.0
        alpha = int(255 * a)
        slide_y = int((1.0 - a) * 18)

        scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(scrim)
        sd.rectangle([0, 620, W, 940], fill=(8, 10, 16, int(105 * a)))
        scrim = scrim.filter(ImageFilter.GaussianBlur(45))
        pil = Image.alpha_composite(pil, scrim)

        f_fin = ImageFont.truetype(bold_path, 68)
        lines = ["THE FUTURE IS", "OURS TO BUILD."]
        for idx, txt in enumerate(lines):
            bb = draw.textbbox((0, 0), txt, font=f_fin)
            tw = bb[2] - bb[0]
            y_pos = 700 + idx * 88 + slide_y
            color = (255, 255, 255, alpha) if idx == 0 else (255, 155, 45, alpha)
            draw.text(((W - tw) // 2 + 3, y_pos + 3), txt, font=f_fin, fill=(0, 0, 0, int(alpha * 0.65)))
            draw.text(((W - tw) // 2, y_pos), txt, font=f_fin, fill=color)

    # 4. Closing Subtle Branding: SAN DIGITAL / sandigitalservices.online (00:57.65 - 01:00.00)
    if 57.65 <= global_t <= 60.00:
        if global_t < 58.35:
            a = ease_in_out((global_t - 57.65) / 0.70)
        elif global_t > 59.55:
            a = ease_in_out((60.00 - global_t) / 0.45)
        else:
            a = 1.0
        alpha = int(255 * a)

        scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(scrim)
        sd.rectangle([0, 720, W, 1060], fill=(6, 9, 14, int(115 * a)))
        scrim = scrim.filter(ImageFilter.GaussianBlur(45))
        pil = Image.alpha_composite(pil, scrim)

        f_brand = ImageFont.truetype(bold_path, 66)
        f_web = ImageFont.truetype(med_path, 34)

        b_txt = "SAN DIGITAL"
        bb = draw.textbbox((0, 0), b_txt, font=f_brand)
        bw = bb[2] - bb[0]
        draw.text(((W - bw) // 2 + 2, 815 + 2), b_txt, font=f_brand, fill=(0, 0, 0, int(alpha * 0.6)))
        draw.text(((W - bw) // 2, 815), b_txt, font=f_brand, fill=(255, 255, 255, alpha))

        lh = int(145 * a)
        draw.rectangle([W // 2 - lh, 902, W // 2 + lh, 905], fill=(255, 145, 30, int(alpha * 0.85)))

        w_txt = "sandigitalservices.online"
        wb = draw.textbbox((0, 0), w_txt, font=f_web)
        ww = wb[2] - wb[0]
        draw.text(((W - ww) // 2 + 2, 926 + 2), w_txt, font=f_web, fill=(0, 0, 0, int(alpha * 0.55)))
        draw.text(((W - ww) // 2, 926), w_txt, font=f_web, fill=(235, 240, 248, int(alpha * 0.92)))

    out = Image.alpha_composite(pil, overlay).convert("RGB")
    return np.array(out, dtype=np.uint8)


def resolve_plate_path(shot_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        p = PLATES_DIR / f"{shot_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No plate found for {shot_id} in {PLATES_DIR}")


def render_single_shot(args: tuple) -> str:
    idx, shot = args
    plate_path = resolve_plate_path(shot["id"])
    img = prep_plate(plate_path)
    depth = compute_depth_map(img, shot["id"])

    # Extend clip slightly on both ends to allow clean cross-dissolves
    pad_pre = XFADE_DUR * 0.5 if idx > 0 else 0.0
    pad_post = XFADE_DUR * 0.5 if idx < len(TIMELINE) - 1 else 0.0
    t_start = shot["t0"] - pad_pre
    t_end = shot["t1"] + pad_post
    dur = t_end - t_start
    n_frames = max(1, int(round(dur * FPS)))

    # Precompute base coordinate grid and subtle vignette mask
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.5, H * 0.5
    vx = (xx - cx) / (W * 0.55)
    vy = (yy - cy) / (H * 0.55)
    vignette = np.clip(1.0 - 0.16 * (vx * vx + vy * vy), 0.74, 1.0).astype(np.float32)

    out_mp4 = SHOT_CLIPS_DIR / f"{idx:02d}_{shot['id']}.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    motion = shot["motion"]
    # Always overscan by 8% so depth parallax never reveals borders
    base_scale = 1.08

    for fi in range(n_frames):
        u = fi / max(n_frames - 1, 1)
        eu = ease_in_out(u)
        global_t = t_start + fi / FPS

        # Camera translation & zoom + 3D depth-weighted parallax displacement
        if motion == "aerial_push":
            scale = base_scale + 0.08 * eu
            tx, ty = 0.0, -18.0 * (eu - 0.5)
            px, py = 12.0 * (eu - 0.5), -20.0 * (eu - 0.5)
        elif motion == "aerial_pull":
            scale = base_scale + 0.09 * (1.0 - eu)
            tx, ty = 0.0, 12.0 * (eu - 0.5)
            px, py = -10.0 * (eu - 0.5), 14.0 * (eu - 0.5)
        elif motion == "crane_up":
            scale = base_scale + 0.05 * eu
            tx, ty = 0.0, 28.0 * (0.5 - eu)
            px, py = 6.0 * (eu - 0.5), -26.0 * (eu - 0.5)
        elif motion == "dolly_right":
            scale = base_scale + 0.04 * eu
            tx, ty = -26.0 * (eu - 0.5), 0.0
            px, py = -28.0 * (eu - 0.5), 0.0
        elif motion == "dolly_left":
            scale = base_scale + 0.04 * eu
            tx, ty = 26.0 * (eu - 0.5), 0.0
            px, py = 28.0 * (eu - 0.5), 0.0
        elif motion == "track_left":
            scale = base_scale + 0.06 * eu
            tx, ty = 32.0 * (eu - 0.5), -8.0 * (eu - 0.5)
            px, py = 32.0 * (eu - 0.5), -6.0 * (eu - 0.5)
        elif motion == "orbit_gentle":
            ang = (eu - 0.5) * math.pi
            scale = base_scale + 0.05 * eu
            tx, ty = 20.0 * math.sin(ang), -10.0 * math.cos(ang)
            px, py = 26.0 * math.sin(ang), -10.0 * (eu - 0.5)
        else:  # slow_push
            scale = base_scale + 0.07 * eu
            tx, ty = 10.0 * (eu - 0.5), -10.0 * (eu - 0.5)
            px, py = 14.0 * (eu - 0.5), -12.0 * (eu - 0.5)

        # Depth-weighted 3D parallax mapping (foreground moves more than background)
        d_shift = depth - 0.45
        map_x = (xx - cx) / scale + cx + tx + px * d_shift
        map_y = (yy - cy) / scale + cy + ty + py * d_shift

        warped = cv2.remap(
            img,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        # Cinematic color grade & subtle vignette
        graded = grade_frame(warped, shot["warmth"], vignette)

        # Subtle atmospheric light motes
        graded = draw_particles(graded, global_t, shot["particles"], seed=100 + idx)

        # Crisp documentary motion graphics & titles
        final_frame = apply_title_and_overlays(graded, global_t, shot["chapter"])

        proc.stdin.write(final_frame.tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg shot render failed for {shot['id']}")
    print(f"Rendered shot {idx:02d} ({shot['id']}, {n_frames} frames) -> {out_mp4.name}")
    return str(out_mp4)


def build_thumbnail():
    """Generate high-quality 1080x1920 vertical thumbnail from hero Scene 1 plate."""
    hero = prep_plate(resolve_plate_path("scene1_shot2"))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vx = (xx - W * 0.5) / (W * 0.55)
    vy = (yy - H * 0.5) / (H * 0.55)
    vignette = np.clip(1.0 - 0.18 * (vx * vx + vy * vy), 0.72, 1.0).astype(np.float32)
    graded = grade_frame(hero, 0.02, vignette)
    thumb_arr = apply_title_and_overlays(graded, 2.5, None)
    out_thumb = DELIV / "SAN_Digital_The_World_2035_Thumbnail.jpg"
    Image.fromarray(thumb_arr).save(out_thumb, "JPEG", quality=95, subsampling=0)
    print(f"Generated high-quality thumbnail -> {out_thumb}")


def concat_with_xfades(shot_files: list[str]) -> Path:
    """Assemble all 14 rendered shots with smooth cinematic cross-dissolves into exact 60.00s."""
    inputs = []
    for f in shot_files:
        inputs.extend(["-i", f])

    filter_parts = []
    prev_label = "[0:v]"
    # Each transition occurs at the nominal boundary minus half-overlap
    for i in range(1, len(TIMELINE)):
        offset = TIMELINE[i]["t0"] - XFADE_DUR * 0.5
        out_label = f"[v{i}]" if i < len(TIMELINE) - 1 else "[vout]"
        filter_parts.append(
            f"{prev_label}[{i}:v]xfade=transition=fade:duration={XFADE_DUR:.3f}:offset={offset:.3f}{out_label}"
        )
        prev_label = out_label

    # Subtle 0.35s fade-in from black at start and 0.55s fade-out at 59.45s
    filter_parts.append(
        "[vout]fade=t=in:st=0:d=0.35,fade=t=out:st=59.45:d=0.55,trim=duration=60.0,setpts=PTS-STARTPTS[vfinal]"
    )

    video_no_subs = BUILD / "video_master_nosubs.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vfinal]",
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            str(video_no_subs),
        ],
        check=True,
    )
    print(f"Assembled 60s video timeline with cinematic transitions -> {video_no_subs}")
    return video_no_subs


def main():
    # Pre-warm depth maps sequentially so model loads once cleanly
    for shot in TIMELINE:
        img = prep_plate(resolve_plate_path(shot["id"]))
        compute_depth_map(img, shot["id"])

    # Render all 14 shots in parallel across CPU cores
    workers = min(4, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        shot_files = list(ex.map(render_single_shot, list(enumerate(TIMELINE))))

    concat_with_xfades(shot_files)
    build_thumbnail()


if __name__ == "__main__":
    main()
