#!/usr/bin/env python3
"""shibori (絞り) — Intelligent 3-Stage AI Photo Selector & Culler for RAW Shoots.

Turns a folder of hundreds or thousands of Sony .ARW / RAW files into a curated,
diverse set of hero keepers with optional Adobe .xmp star ratings and autolab grading.

Stages:
  1. Fast Local Triage & Burst Clustering (zero API cost, ~15ms/ARW via seek-only TIFF/JPEG):
     - Parses EXIF (DateTimeOriginal, focal length, aperture, shutter, ISO, orientation)
     - Extracts embedded JPEG preview directly via seek() (avoids reading full 60MB RAWs)
     - Computes center-weighted Laplacian sharpness, exposure health, and 64-bit dHash
     - Groups rapid bursts / near-duplicates and keeps the sharpest take per moment
     - Tracks `burst_size` as a photographer-intent signal
  2. Contact-Sheet Vision Culling (Gemini Vision, 16 frames per sheet, parallel):
     - Evaluates labeled 4x4 contact sheets for composition, light, story, editorial potential
     - Rejects throwaways, backs of heads, clutter, and redundant angles
  3. High-Res Hero Verification & Diversity-Aware Ranking (MMR-style):
     - Inspects shortlisted finalists at high resolution (2x2 sheets) to catch closed eyes,
       missed focus, diffraction, and edge distractions
     - Scores across 5 editorial dimensions and picks top N enforcing visual, temporal,
       and genre diversity (`--flow all|portraits|landscapes`)
"""

import argparse
import base64
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageStat

DEFAULT_MODEL = os.environ.get("SHIBORI_MODEL", "gemini-3.8-flash")

RAW_EXTS = {".arw", ".cr3", ".nef", ".raf", ".dng"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALL_EXTS = RAW_EXTS | IMG_EXTS

LAPLACIAN_KERNEL = ImageFilter.Kernel(
    size=(3, 3),
    kernel=(-1, -1, -1, -1, 8, -1, -1, -1, -1),
    scale=1,
    offset=0,
)


def load_api_key() -> str:
    """Load GEMINI_API_KEY from environment or standard .env locations."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip()

    candidates = [
        Path.cwd() / ".env",
        Path.home() / ".config" / "shibori" / ".env",
        Path.home() / ".env",
    ]
    for env_file in candidates:
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith(("GEMINI_API_KEY=", "GOOGLE_API_KEY=")):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError(
        "Missing GEMINI_API_KEY. Set it via `export GEMINI_API_KEY=...` or in `.env` / `~/.config/shibori/.env`."
    )


@dataclass
class PhotoMeta:
    path: str
    filename: str
    timestamp: float = 0.0
    datetime_str: str = ""
    orientation: int = 1
    focal_mm: float = 0.0
    f_number: float = 0.0
    exposure_s: float = 0.0
    iso: int = 0
    dhash: int = 0
    sharpness: float = 0.0
    exposure_score: float = 0.0
    tonal_richness: float = 0.0
    tech_score: float = 0.0
    burst_id: int = -1
    burst_size: int = 1
    cull_score: float = 0.0
    genre: str = "other"
    cull_note: str = ""
    hero_scores: dict[str, float] = field(default_factory=dict)
    hero_total: float = 0.0
    hero_verdict: str = ""
    micro_flaws: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 1: Ultra-Fast Seek-Only Sony ARW EXIF + Embedded JPEG Extractor
# ---------------------------------------------------------------------------

def parse_arw_meta_and_jpeg(path: Path) -> tuple[dict[str, Any], bytes]:
    """Read EXIF metadata + largest embedded JPEG from a Sony ARW via seek() only."""
    meta: dict[str, Any] = {}
    with open(path, "rb") as f:
        hdr = f.read(8)
        if len(hdr) < 8 or hdr[:2] not in (b"II", b"MM"):
            return meta, b""
        endian = "<" if hdr[:2] == b"II" else ">"
        ifd0_off = struct.unpack(endian + "I", hdr[4:8])[0]

        def read_ifd(off: int) -> tuple[dict[int, tuple[int, int, int, bytes]], int]:
            f.seek(off)
            raw_n = f.read(2)
            if len(raw_n) < 2:
                return {}, 0
            n = struct.unpack(endian + "H", raw_n)[0]
            if n > 256:
                return {}, 0
            raw = f.read(n * 12)
            if len(raw) < n * 12:
                return {}, 0
            nxt_raw = f.read(4)
            nxt = struct.unpack(endian + "I", nxt_raw)[0] if len(nxt_raw) == 4 else 0
            entries: dict[int, tuple[int, int, int, bytes]] = {}
            for i in range(n):
                chunk = raw[i * 12 : (i + 1) * 12]
                tag, typ, cnt, val_off = struct.unpack(endian + "HHII", chunk)
                entries[tag] = (typ, cnt, val_off, chunk[8:12])
            return entries, nxt

        def read_str(entry: tuple[int, int, int, bytes]) -> str:
            _, cnt, val_off, val_bytes = entry
            if cnt <= 4:
                return val_bytes[:cnt].rstrip(b"\x00").decode("ascii", errors="ignore").strip()
            f.seek(val_off)
            return f.read(min(cnt, 64)).rstrip(b"\x00").decode("ascii", errors="ignore").strip()

        def read_rat(entry: tuple[int, int, int, bytes]) -> float:
            _, _, val_off, _ = entry
            f.seek(val_off)
            raw_r = f.read(8)
            if len(raw_r) < 8:
                return 0.0
            num, den = struct.unpack(endian + "II", raw_r)
            return num / den if den else 0.0

        ifd0, ifd1_off = read_ifd(ifd0_off)
        if 274 in ifd0:
            meta["orientation"] = struct.unpack(endian + "H", ifd0[274][3][:2])[0]

        sub_offsets: list[int] = []
        if 330 in ifd0:
            _, cnt, val_off, _ = ifd0[330]
            if cnt == 1:
                sub_offsets.append(val_off)
            elif 1 < cnt <= 16:
                f.seek(val_off)
                sub_offsets.extend(struct.unpack(endian + f"{cnt}I", f.read(4 * cnt)))

        jpeg_off = 0
        jpeg_len = 0
        for off in [ifd0_off, ifd1_off] + sub_offsets:
            if not off:
                continue
            entries, _ = read_ifd(off)
            if 513 in entries and 514 in entries:
                o, l = entries[513][2], entries[514][2]
                if l > jpeg_len and l < 25_000_000:
                    jpeg_off, jpeg_len = o, l

        if 34665 in ifd0:
            exif, _ = read_ifd(ifd0[34665][2])
            if 36867 in exif:
                meta["datetime"] = read_str(exif[36867])
            if 37386 in exif:
                meta["focal_mm"] = round(read_rat(exif[37386]), 1)
            if 33437 in exif:
                meta["f_number"] = round(read_rat(exif[33437]), 1)
            if 33434 in exif:
                meta["exposure_s"] = round(read_rat(exif[33434]), 5)
            if 34855 in exif:
                meta["iso"] = struct.unpack(endian + "H", exif[34855][3][:2])[0]

        jpeg_bytes = b""
        if jpeg_off and jpeg_len:
            f.seek(jpeg_off)
            jpeg_bytes = f.read(jpeg_len)
        return meta, jpeg_bytes


def apply_exif_orientation(im: Image.Image, orientation: int) -> Image.Image:
    if orientation == 3:
        return im.rotate(180, expand=True)
    if orientation == 6:
        return im.rotate(270, expand=True)
    if orientation == 8:
        return im.rotate(90, expand=True)
    return im


def load_preview_and_meta(path: Path) -> tuple[dict[str, Any], Image.Image]:
    ext = path.suffix.lower()
    meta: dict[str, Any] = {}
    im: Image.Image | None = None

    if ext == ".arw":
        try:
            meta, jb = parse_arw_meta_and_jpeg(path)
            if jb:
                im = Image.open(io.BytesIO(jb)).convert("RGB")
                im = apply_exif_orientation(im, int(meta.get("orientation", 1)))
        except Exception:
            im = None

    if im is None and ext in RAW_EXTS:
        if shutil.which("rawcat"):
            res = subprocess.run(
                ["rawcat", "--stdout-png", "-w", "1024", "--no-cache", str(path)],
                capture_output=True,
                check=True,
            )
            im = Image.open(io.BytesIO(res.stdout)).convert("RGB")
        else:
            raise RuntimeError(f"Cannot decode {ext} without `rawcat` installed on PATH")
    elif im is None:
        im = Image.open(path).convert("RGB")

    return meta, im


def compute_dhash(im: Image.Image) -> int:
    """64-bit perceptual difference hash (9x8 grayscale)."""
    small = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = small.tobytes()
    bits = 0
    for r in range(8):
        row = r * 9
        for c in range(8):
            bits = (bits << 1) | (1 if px[row + c] > px[row + c + 1] else 0)
    return bits


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_technical_metrics(im: Image.Image) -> tuple[float, float, float, float]:
    """Compute center-weighted sharpness, exposure health, and tonal richness."""
    w, h = im.size
    scale = 640.0 / max(w, h)
    work = im.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)
    gray = work.convert("L")

    lap_full = gray.filter(LAPLACIAN_KERNEL)
    full_var = ImageStat.Stat(lap_full).var[0]
    cw, ch = work.size
    box = (int(cw * 0.2), int(ch * 0.2), int(cw * 0.8), int(ch * 0.8))
    lap_center = gray.crop(box).filter(LAPLACIAN_KERNEL)
    center_var = ImageStat.Stat(lap_center).var[0]
    sharpness = 0.70 * center_var + 0.30 * full_var

    hist = gray.histogram()
    total_px = sum(hist) or 1
    mean_luma = ImageStat.Stat(gray).mean[0]
    std_luma = ImageStat.Stat(gray).stddev[0]
    pct_black = sum(hist[:8]) / total_px
    pct_white = sum(hist[248:]) / total_px

    exp_score = 1.0
    if mean_luma < 25:
        exp_score *= max(0.15, mean_luma / 25.0)
    elif mean_luma > 225:
        exp_score *= max(0.15, (255.0 - mean_luma) / 30.0)
    if pct_white > 0.28:
        exp_score *= max(0.3, 1.0 - (pct_white - 0.28) * 1.5)
    if pct_black > 0.45:
        exp_score *= max(0.4, 1.0 - (pct_black - 0.45) * 1.2)

    tonal_richness = min(1.0, std_luma / 65.0)
    sharp_norm = min(1.0, math.log1p(sharpness) / 7.5)
    tech_score = round(100.0 * (0.58 * sharp_norm + 0.27 * exp_score + 0.15 * tonal_richness), 2)
    return round(sharpness, 1), round(exp_score, 3), round(tonal_richness, 3), tech_score


def parse_exif_dt(dt_str: str, fallback_mtime: float) -> float:
    if dt_str:
        try:
            return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S").timestamp()
        except ValueError:
            pass
    return fallback_mtime


def scan_shoot(
    shoot_dir: Path,
    cache_dir: Path,
    max_scan: int | None = None,
    workers: int = 12,
) -> list[PhotoMeta]:
    """Scan all RAW/image files in shoot_dir and compute fast local triage metrics."""
    files: list[Path] = []
    for entry in os.scandir(shoot_dir):
        if entry.is_file() and Path(entry.name).suffix.lower() in ALL_EXTS:
            files.append(Path(entry.path))
    files.sort(key=lambda p: p.name)
    total_found = len(files)
    if max_scan and len(files) > max_scan:
        step = len(files) / max_scan
        files = [files[int(i * step)] for i in range(max_scan)]
    print(f"[Stage 1] Scanning {len(files)} of {total_found} photos in {shoot_dir} ({workers} workers)...", flush=True)

    thumbs_dir = cache_dir / "thumbs_420"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def process_one(path: Path) -> PhotoMeta | None:
        try:
            meta_dict, im = load_preview_and_meta(path)
            dh = compute_dhash(im)
            sharp, exp_s, tonal, tech = compute_technical_metrics(im)
            dt_str = str(meta_dict.get("datetime") or "")
            ts = parse_exif_dt(dt_str, path.stat().st_mtime)

            thumb_path = thumbs_dir / f"{path.stem}.jpg"
            if not thumb_path.exists():
                t_im = im.copy()
                t_im.thumbnail((420, 420), Image.Resampling.BILINEAR)
                t_im.save(thumb_path, quality=82)

            return PhotoMeta(
                path=str(path),
                filename=path.name,
                timestamp=ts,
                datetime_str=dt_str,
                orientation=int(meta_dict.get("orientation", 1)),
                focal_mm=float(meta_dict.get("focal_mm", 0.0)),
                f_number=float(meta_dict.get("f_number", 0.0)),
                exposure_s=float(meta_dict.get("exposure_s", 0.0)),
                iso=int(meta_dict.get("iso", 0)),
                dhash=dh,
                sharpness=sharp,
                exposure_score=exp_s,
                tonal_richness=tonal,
                tech_score=tech,
            )
        except Exception as e:
            print(f"  [warn] skipped {path.name}: {e}", file=sys.stderr)
            return None

    results: list[PhotoMeta] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, item in enumerate(ex.map(process_one, files), 1):
            if item is not None:
                results.append(item)
            if i % 100 == 0 or i == len(files):
                print(f"  scanned {i}/{len(files)} ({time.time() - t0:.1f}s)", flush=True)

    results.sort(key=lambda m: (m.timestamp, m.filename))
    return results


def cluster_bursts(photos: list[PhotoMeta], burst_window_s: float = 6.0) -> list[PhotoMeta]:
    """Group consecutive bursts / near-duplicates and pick the sharpest frame per burst."""
    if not photos:
        return []
    clusters: list[list[PhotoMeta]] = [[photos[0]]]
    for p in photos[1:]:
        prev = clusters[-1][-1]
        dt = abs(p.timestamp - prev.timestamp)
        dist = hamming_dist(p.dhash, prev.dhash)
        same_burst = (dt <= burst_window_s and dist <= 16) or (dt <= 45.0 and dist <= 8)
        if same_burst:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    winners: list[PhotoMeta] = []
    for bid, group in enumerate(clusters):
        best = max(group, key=lambda m: m.tech_score)
        best.burst_id = bid
        best.burst_size = len(group)
        winners.append(best)

    print(
        f"[Stage 1] Burst clustering: {len(photos)} photos -> {len(winners)} distinct moments "
        f"(eliminated {len(photos) - len(winners)} burst/dup frames)",
        flush=True,
    )
    return winners


def cap_candidates_intelligently(winners: list[PhotoMeta], max_candidates: int) -> list[PhotoMeta]:
    """Stratify across time while favoring worked bursts & technically sharp frames."""
    if len(winners) <= max_candidates:
        return winners
    buckets = max(1, max_candidates // 2)
    per_bucket = max(1, math.ceil(max_candidates / buckets))
    b_size = len(winners) / buckets
    selected: list[PhotoMeta] = []
    for b in range(buckets):
        lo = int(b * b_size)
        hi = int((b + 1) * b_size)
        chunk = winners[lo:hi]
        chunk_sorted = sorted(
            chunk,
            key=lambda m: m.tech_score + min(12.0, math.log2(max(1, m.burst_size)) * 4.5),
            reverse=True,
        )
        selected.extend(chunk_sorted[:per_bucket])
    selected = selected[:max_candidates]
    selected.sort(key=lambda m: (m.timestamp, m.filename))
    print(f"[Stage 1] Stratified {len(winners)} moments -> {len(selected)} top candidates for vision culling", flush=True)
    return selected


# ---------------------------------------------------------------------------
# Stage 2: Contact-Sheet Vision Culling (Gemini Vision, 16 frames/sheet)
# ---------------------------------------------------------------------------

CULL_SYSTEM_PROMPT = """You are a senior Magnum Photos / editorial film photo editor culling a shoot contact sheet.
You are shown a labeled 4x4 contact sheet where each tile has an integer ID `[0]`..`[15]`, filename, focal/aperture, and burst count `xN` (higher `xN` means the photographer intentionally worked that moment).

For EVERY tile ID on the sheet, evaluate its editorial keeper potential (1.0 - 10.0) and tag its genre (`portrait`, `street`, `landscape`, `night`, `architecture`, `detail`, `skip`):
- 8.5 - 10.0: Standout hero frame — compelling light/atmosphere, strong composition, genuine emotion/story, high editorial grading potential.
- 7.0 - 8.4: Strong keeper — solid light and framing, worth high-res review.
- 5.0 - 6.9: Mediocre snapshot — flat light, cluttered background, awkward framing, or ordinary subject.
- 1.0 - 4.9: Reject (`skip`) — accidental shot, blurry, backs of heads, messy food/table snap, uninspiring wall/floor, or redundant angle.

BE SELECTIVE AND CRITICAL. Most frames in a real shoot are 4-6. Only give 8.0+ to genuinely special frames.
Return ONLY valid JSON:
{
  "frames": [
    {"id": 0, "score": 7.5, "genre": "portrait", "note": "short 6-10 word editorial note"}
  ]
}"""


def call_gemini_json(
    system_prompt: str,
    user_parts: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    api_key = load_api_key()
    gen_config: dict[str, Any] = {
        "temperature": 0.15,
        "responseMimeType": "application/json",
    }
    if thinking_level and model.startswith(("gemini-3", "gemini-4")):
        gen_config["thinkingConfig"] = {"thinkingLevel": thinking_level}

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": gen_config,
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = ((data["candidates"][0].get("content") or {}).get("parts")) or []
            raw = "".join(p.get("text", "") for p in parts).strip()
            return json.loads(raw)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (429, 500, 503) and attempt < 2:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {e.code}: {body}") from None
        except Exception:
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    return {}


def build_contact_sheet(
    items: list[PhotoMeta],
    thumbs_dir: Path,
    out_path: Path,
    cols: int = 4,
    tile_w: int = 420,
    tile_h: int = 315,
    high_res: bool = False,
) -> Path:
    rows = max(1, math.ceil(len(items) / cols))
    bar_h = 28
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + bar_h)), (16, 16, 16))
    for i, m in enumerate(items):
        if high_res:
            _, im = load_preview_and_meta(Path(m.path))
        else:
            t_path = thumbs_dir / f"{Path(m.path).stem}.jpg"
            im = Image.open(t_path).convert("RGB") if t_path.exists() else load_preview_and_meta(Path(m.path))[1]
        im.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS if high_res else Image.Resampling.BILINEAR)
        tile = Image.new("RGB", (tile_w, tile_h + bar_h), (22, 22, 22))
        tile.paste(im, ((tile_w - im.width) // 2, (tile_h - im.height) // 2))
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, tile_h, tile_w, tile_h + bar_h], fill=(10, 10, 10))
        exif_tag = f"{int(m.focal_mm)}mm f/{m.f_number}" if m.focal_mm else ""
        burst_tag = f" x{m.burst_size}" if m.burst_size > 1 else ""
        label = f"[{i}] {Path(m.filename).stem} {exif_tag}{burst_tag}"
        draw.text((8, tile_h + 7), label[:52], fill=(245, 245, 245))
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * tile_w, r * (tile_h + bar_h)))
    sheet.save(out_path, quality=88)
    return out_path


def run_contact_sheet_culling(
    candidates: list[PhotoMeta],
    cache_dir: Path,
    flow: str,
    model: str,
) -> list[PhotoMeta]:
    thumbs_dir = cache_dir / "thumbs_420"
    sheets_dir = cache_dir / "cull_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    chunks = [candidates[i : i + 16] for i in range(0, len(candidates), 16)]
    print(f"[Stage 2] Vision culling {len(candidates)} candidates across {len(chunks)} contact sheet(s)...", flush=True)

    flow_hint = ""
    if flow == "portraits":
        flow_hint = "\nUSER FLOW PREFERENCE: Prioritize **portraits & human moments** (score pure empty landscapes <= 6.0)."
    elif flow == "landscapes":
        flow_hint = "\nUSER FLOW PREFERENCE: Prioritize **landscapes, street, architecture & atmospheric travel scenes** (score posed portraits <= 6.0)."

    def cull_sheet(args_tuple: tuple[int, list[PhotoMeta]]) -> None:
        idx, chunk = args_tuple
        sheet_path = sheets_dir / f"sheet_{idx:02d}.jpg"
        build_contact_sheet(chunk, thumbs_dir, sheet_path, cols=4, tile_w=420, tile_h=315, high_res=False)
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        user_parts = [
            {"text": f"Contact sheet {idx + 1}/{len(chunks)} containing {len(chunk)} frames ([0]..[{len(chunk)-1}]).{flow_hint}"},
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
        ]
        res = call_gemini_json(CULL_SYSTEM_PROMPT, user_parts, model=model, thinking_level="LOW")
        for f_item in res.get("frames") or []:
            fid = int(f_item.get("id", -1))
            if 0 <= fid < len(chunk):
                chunk[fid].cull_score = round(float(f_item.get("score", 0.0)), 2)
                chunk[fid].genre = str(f_item.get("genre") or "other").lower()
                chunk[fid].cull_note = str(f_item.get("note") or "")

    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as ex:
        list(ex.map(cull_sheet, enumerate(chunks)))

    candidates.sort(key=lambda m: (m.cull_score, m.tech_score), reverse=True)
    return candidates


# ---------------------------------------------------------------------------
# Stage 3: High-Res Hero Verification & Diversity-Aware Selection
# ---------------------------------------------------------------------------

HERO_SYSTEM_PROMPT = """You are a senior Magnum / Leica editorial photo editor making final hero selections from a high-resolution 2x2 inspection sheet.
Inspect EVERY frame `[0]`..`[k]` closely for micro-flaws that thumbnails hide:
- Missed focus / soft eyes or face on portraits
- Closed eyes, mid-blink, awkward mid-speech expression, unflattering pose
- Distracting poles/trash/people cutting through the subject
- Blown-out highlights on faces or completely unrecoverable flat light

Score each frame 1.0-10.0 on 5 dimensions:
1. `composition`: framing, balance, leading lines, negative space, decisive geometry
2. `lighting_and_mood`: quality of light, atmosphere, rim light, mist, neon, golden hour
3. `story_and_emotion`: human connection, candid timing, narrative pull
4. `technical_execution`: true sharpness on subject, clean focus, salvageable exposure
5. `grading_potential`: how dramatically this frame will shine with editorial film color grading

Return ONLY valid JSON:
{
  "frames": [
    {
      "id": 0,
      "scores": {
        "composition": 8.5,
        "lighting_and_mood": 8.8,
        "story_and_emotion": 8.2,
        "technical_execution": 8.5,
        "grading_potential": 9.0
      },
      "micro_flaws": ["optional concise flaw if any"],
      "verdict": "1 crisp sentence explaining why this is or isn't a hero keeper"
    }
  ]
}"""


def run_hero_verification(
    shortlist: list[PhotoMeta],
    cache_dir: Path,
    model: str,
) -> list[PhotoMeta]:
    """High-res 2x2 inspection (820px/tile) on shortlisted finalists."""
    sheets_dir = cache_dir / "hero_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    chunks = [shortlist[i : i + 4] for i in range(0, len(shortlist), 4)]
    print(f"[Stage 3] High-res hero verification on {len(shortlist)} finalists ({len(chunks)} 2x2 sheets)...", flush=True)

    def inspect_chunk(args_tuple: tuple[int, list[PhotoMeta]]) -> None:
        idx, chunk = args_tuple
        sheet_path = sheets_dir / f"hero_{idx:02d}.jpg"
        build_contact_sheet(chunk, cache_dir / "thumbs_420", sheet_path, cols=2, tile_w=820, tile_h=620, high_res=True)
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        meta_lines = [
            f"[{i}] {m.filename} | {int(m.focal_mm)}mm f/{m.f_number} ISO {m.iso} | burst x{m.burst_size} | tech={m.tech_score}"
            for i, m in enumerate(chunk)
        ]
        user_parts = [
            {"text": "High-res 2x2 finalist inspection sheet:\n" + "\n".join(meta_lines)},
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
        ]
        res = call_gemini_json(HERO_SYSTEM_PROMPT, user_parts, model=model, thinking_level="MEDIUM")
        for f_item in res.get("frames") or []:
            fid = int(f_item.get("id", -1))
            if 0 <= fid < len(chunk):
                sc = f_item.get("scores") or {}
                dims = {k: round(float(v), 2) for k, v in sc.items() if isinstance(v, (int, float))}
                chunk[fid].hero_scores = dims
                if dims:
                    avg = (
                        0.24 * dims.get("composition", 7.0)
                        + 0.24 * dims.get("lighting_and_mood", 7.0)
                        + 0.20 * dims.get("story_and_emotion", 7.0)
                        + 0.14 * dims.get("technical_execution", 7.0)
                        + 0.18 * dims.get("grading_potential", 7.0)
                    )
                    chunk[fid].hero_total = round(avg, 2)
                chunk[fid].micro_flaws = [str(x) for x in (f_item.get("micro_flaws") or [])]
                chunk[fid].hero_verdict = str(f_item.get("verdict") or "")

    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as ex:
        list(ex.map(inspect_chunk, enumerate(chunks)))

    return shortlist


def select_diverse_heroes(finalists: list[PhotoMeta], top_n: int, flow: str) -> list[PhotoMeta]:
    """Greedy diversity-aware selection (visual uniqueness + temporal spread + genre balance)."""
    pool = [m for m in finalists if m.hero_total > 0 and m.genre != "skip"]
    if flow == "portraits":
        p_pool = [m for m in pool if m.genre == "portrait"]
        if len(p_pool) >= top_n:
            pool = p_pool
    elif flow == "landscapes":
        l_pool = [m for m in pool if m.genre in ("landscape", "street", "architecture", "night")]
        if len(l_pool) >= top_n:
            pool = l_pool

    chosen: list[PhotoMeta] = []
    remaining = list(pool)

    while remaining and len(chosen) < top_n:
        best_item = None
        best_eff = -1e9
        for cand in remaining:
            if any(hamming_dist(cand.dhash, c.dhash) < 10 for c in chosen):
                continue
            eff = cand.hero_total
            if any(abs(cand.timestamp - c.timestamp) < 90.0 for c in chosen):
                eff -= 0.45
            if flow == "all" and chosen:
                same_genre = sum(1 for c in chosen if c.genre == cand.genre)
                eff -= 0.15 * max(0, same_genre - 1)
            if eff > best_eff:
                best_eff = eff
                best_item = cand
        if best_item is None:
            remaining.sort(key=lambda m: m.hero_total, reverse=True)
            chosen.append(remaining.pop(0))
        else:
            chosen.append(best_item)
            remaining.remove(best_item)

    chosen.sort(key=lambda m: m.hero_total, reverse=True)
    return chosen


def write_xmp_rating(raw_path: Path, rating: int) -> Path:
    """Write minimal non-destructive Adobe XMP sidecar with star rating (Lightroom / koma compatible)."""
    xmp_path = raw_path.with_suffix(".xmp")
    xml = f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmp:Rating="{rating}"/>
 </rdf:RDF>
</x:xmpmeta>
"""
    xmp_path.write_text(xml, encoding="utf-8")
    return xmp_path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="shibori",
        description="shibori (絞り) — Intelligent 3-Stage AI Photo Selector for RAW shoots.",
    )
    parser.add_argument("shoot_dir", type=Path, help="Folder containing .ARW / RAW / image files")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("./selector_out"))
    parser.add_argument("--top", type=int, default=8, help="Number of hero photos to select (default: 8)")
    parser.add_argument("--flow", choices=["all", "portraits", "landscapes"], default="all")
    parser.add_argument("--max-scan", type=int, default=None, help="Optional cap on total files scanned")
    parser.add_argument("--max-candidates", type=int, default=96, help="Max burst winners sent to Stage 2 culling (default: 96)")
    parser.add_argument("--burst-window", type=float, default=6.0, help="Seconds window for burst grouping (default: 6.0)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel I/O workers for Stage 1 scan (default: 12)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    parser.add_argument("--write-xmp", action="store_true", help="Write 5-star .xmp sidecars next to winning RAWs")
    parser.add_argument("--exclude-json", type=Path, default=None, help="Exclude filenames/hashes already picked in a prior selected.json")
    args = parser.parse_args()

    if not args.shoot_dir.is_dir():
        print(f"Error: directory not found: {args.shoot_dir}", file=sys.stderr)
        sys.exit(1)

    t_start = time.time()
    out_dir = args.out_dir.resolve()
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    photos = scan_shoot(args.shoot_dir, cache_dir, max_scan=args.max_scan, workers=args.workers)
    if not photos:
        print("No supported photos found.", file=sys.stderr)
        sys.exit(1)
    winners = cluster_bursts(photos, burst_window_s=args.burst_window)
    if args.exclude_json and args.exclude_json.exists():
        prev = json.loads(args.exclude_json.read_text(encoding="utf-8"))
        prev_names = {h["filename"] for h in (prev.get("heroes") or [])}
        prev_hashes = [int(h["dhash"]) for h in (prev.get("heroes") or []) if h.get("dhash")]
        before_n = len(winners)
        winners = [
            m for m in winners
            if m.filename not in prev_names and not any(hamming_dist(m.dhash, ph) < 10 for ph in prev_hashes)
        ]
        print(f"[Stage 1] Excluded {before_n - len(winners)} previously selected moments -> {len(winners)} fresh moments", flush=True)
    candidates = cap_candidates_intelligently(winners, args.max_candidates)

    culled = run_contact_sheet_culling(candidates, cache_dir, flow=args.flow, model=args.model)
    shortlist_n = min(len(culled), max(args.top * 2, 12))
    shortlist = [m for m in culled if m.genre != "skip"][:shortlist_n]

    verified = run_hero_verification(shortlist, cache_dir, model=args.model)
    heroes = select_diverse_heroes(verified, top_n=args.top, flow=args.flow)

    hero_sheet = out_dir / "heroes_contact_sheet.jpg"
    cols = min(4, max(2, math.ceil(math.sqrt(len(heroes)))))
    build_contact_sheet(heroes, cache_dir / "thumbs_420", hero_sheet, cols=cols, tile_w=540, tile_h=405, high_res=True)

    if args.write_xmp:
        for h in heroes:
            write_xmp_rating(Path(h.path), 5)
        print(f"Wrote 5-star .xmp sidecars for {len(heroes)} hero RAWs.", flush=True)

    report = {
        "shoot_dir": str(args.shoot_dir.resolve()),
        "total_scanned": len(photos),
        "distinct_moments": len(winners),
        "vision_culled": len(candidates),
        "shortlisted": len(shortlist),
        "selected_count": len(heroes),
        "flow": args.flow,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "hero_sheet": str(hero_sheet),
        "heroes": [asdict(h) for h in heroes],
    }
    report_path = out_dir / "selected.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== SELECTED TOP {len(heroes)} HEROES ({report['elapsed_seconds']}s) ===", flush=True)
    for rank, h in enumerate(heroes, 1):
        flaw_str = f" | flaws: {', '.join(h.micro_flaws)}" if h.micro_flaws else ""
        print(
            f"  #{rank} {h.filename} [{h.genre}] hero={h.hero_total:.2f}/10 "
            f"(cull={h.cull_score}, tech={h.tech_score}, burst=x{h.burst_size}) — {h.hero_verdict}{flaw_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
