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
import hashlib
import io
import json
import math
import os
import re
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
DEFAULT_HERO_MODEL = os.environ.get("SHIBORI_HERO_MODEL", "gemini-4-neon")
TASTE_PROFILE_PATH = Path(__file__).resolve().parent.parent / "taste_profile.md"
DEFAULT_NO_SELECT_DIR = Path.home() / ".config" / "shibori" / "no_select"


def load_taste_profile() -> str:
    """Load photographer's living taste_profile.md if present."""
    if TASTE_PROFILE_PATH.is_file():
        txt = TASTE_PROFILE_PATH.read_text(encoding="utf-8").strip()
        if txt:
            return f"\n\nPHOTOGRAPHER PERSONAL TASTE PROFILE (HIGH PRIORITY — FOLLOW CLOSELY):\n{txt}"
    return ""


def load_no_select_bundle(no_select_dir: Path | None = None) -> tuple[bytes | None, set[str], int]:
    """Load local no-select people reference strip (in-memory JPEG) and blocked filenames."""
    ns_dir = no_select_dir or DEFAULT_NO_SELECT_DIR
    if not ns_dir.is_dir():
        return None, set(), 0

    blocked: set[str] = set()
    bf_path = ns_dir / "blocked_files.json"
    if bf_path.is_file():
        try:
            blocked.update(json.loads(bf_path.read_text(encoding="utf-8")).get("blocked_filenames") or [])
        except Exception:
            pass

    ref_imgs = sorted(
        p for p in ns_dir.iterdir()
        if p.is_file() and not p.name.startswith("_") and p.suffix.lower() in IMG_EXTS
    )
    if not ref_imgs:
        return None, blocked, 0

    tw, th = 280, 320
    strip = Image.new("RGB", (tw * len(ref_imgs), th), (14, 14, 14))
    for i, rp in enumerate(ref_imgs):
        im = Image.open(rp).convert("RGB")
        im.thumbnail((tw, th), Image.Resampling.LANCZOS)
        strip.paste(im, (i * tw + (tw - im.width) // 2, (th - im.height) // 2))
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=85)
    return buf.getvalue(), blocked, len(ref_imgs)
CACHE_SCHEMA_VERSION = 2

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
    """Compute bokeh-aware top-tile sharpness, exposure health, and tonal richness.

    Divides the frame into a 6x6 grid and averages the top 3 sharpest tiles (with a
    gentle center/upper-subject preference) so tack-sharp f/1.2 portraits with creamy
    bokeh score on par with deep-DOF f/8 landscapes.
    """
    w, h = im.size
    scale = 640.0 / max(w, h)
    work = im.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)
    gray = work.convert("L")
    lap = gray.filter(LAPLACIAN_KERNEL)

    cw, ch = work.size
    grid = 6
    tw = max(1, cw // grid)
    th = max(1, ch // grid)
    tile_scores: list[float] = []
    for r in range(grid):
        for c in range(grid):
            x0, y0 = c * tw, r * th
            x1 = cw if c == grid - 1 else (c + 1) * tw
            y1 = ch if r == grid - 1 else (r + 1) * th
            v = ImageStat.Stat(lap.crop((x0, y0, x1, y1))).var[0]
            # Slightly upweight inner & upper-middle subject zone (where eyes/faces live)
            in_subject_zone = (1 <= c <= 4) and (0 <= r <= 4)
            weight = 1.15 if in_subject_zone else 0.85
            tile_scores.append(v * weight)

    tile_scores.sort(reverse=True)
    top_k = max(1, min(3, len(tile_scores)))
    sharpness = sum(tile_scores[:top_k]) / top_k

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
    sharp_norm = min(1.0, math.log1p(sharpness) / 8.2)
    tech_score = round(100.0 * (0.58 * sharp_norm + 0.27 * exp_score + 0.15 * tonal_richness), 2)
    return round(sharpness, 1), round(exp_score, 3), round(tonal_richness, 3), tech_score


def parse_exif_dt(dt_str: str, fallback_mtime: float) -> float:
    if dt_str:
        try:
            return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S").timestamp()
        except ValueError:
            pass
    return fallback_mtime


def get_persistent_cache_dir(shoot_dir: Path) -> Path:
    """Return a stable per-shoot cache directory under ~/.cache/shibori/."""
    shoot_key = hashlib.sha1(str(shoot_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cdir = base / "shibori" / f"{shoot_dir.name}_{shoot_key}"
    cdir.mkdir(parents=True, exist_ok=True)
    return cdir


def scan_shoot(
    shoot_dir: Path,
    cache_dir: Path,
    max_scan: int | None = None,
    workers: int = 12,
    use_cache: bool = True,
) -> list[PhotoMeta]:
    """Scan all RAW/image files in shoot_dir with persistent per-shoot metadata caching."""
    files: list[tuple[Path, int, int]] = []
    for entry in os.scandir(shoot_dir):
        if entry.is_file() and Path(entry.name).suffix.lower() in ALL_EXTS:
            st = entry.stat()
            files.append((Path(entry.path), st.st_size, st.st_mtime_ns))
    files.sort(key=lambda t: t[0].name)
    total_found = len(files)
    if max_scan and len(files) > max_scan:
        step = len(files) / max_scan
        files = [files[int(i * step)] for i in range(max_scan)]

    thumbs_dir = cache_dir / "thumbs_420"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    meta_cache_path = cache_dir / f"meta_v{CACHE_SCHEMA_VERSION}.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if use_cache and meta_cache_path.is_file():
        for line in meta_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                cached[rec["filename"]] = rec
            except Exception:
                continue

    to_scan: list[tuple[Path, int, int]] = []
    results: list[PhotoMeta] = []
    cache_hits = 0

    for path, fsize, fmtime in files:
        rec = cached.get(path.name)
        thumb_path = thumbs_dir / f"{path.stem}.jpg"
        if (
            use_cache
            and rec is not None
            and rec.get("size") == fsize
            and rec.get("mtime_ns") == fmtime
            and thumb_path.is_file()
        ):
            cache_hits += 1
            results.append(
                PhotoMeta(
                    path=str(path),
                    filename=path.name,
                    timestamp=float(rec.get("timestamp", 0.0)),
                    datetime_str=str(rec.get("datetime_str", "")),
                    orientation=int(rec.get("orientation", 1)),
                    focal_mm=float(rec.get("focal_mm", 0.0)),
                    f_number=float(rec.get("f_number", 0.0)),
                    exposure_s=float(rec.get("exposure_s", 0.0)),
                    iso=int(rec.get("iso", 0)),
                    dhash=int(rec.get("dhash", 0)),
                    sharpness=float(rec.get("sharpness", 0.0)),
                    exposure_score=float(rec.get("exposure_score", 0.0)),
                    tonal_richness=float(rec.get("tonal_richness", 0.0)),
                    tech_score=float(rec.get("tech_score", 0.0)),
                )
            )
        else:
            to_scan.append((path, fsize, fmtime))

    t0 = time.time()
    print(
        f"[Stage 1] {len(files)} of {total_found} photos in {shoot_dir} "
        f"(cache hits: {cache_hits}, to scan: {len(to_scan)}, workers={workers})...",
        flush=True,
    )

    def process_one(item_tuple: tuple[Path, int, int]) -> tuple[PhotoMeta, dict[str, Any]] | None:
        path, fsize, fmtime = item_tuple
        try:
            meta_dict, im = load_preview_and_meta(path)
            dh = compute_dhash(im)
            sharp, exp_s, tonal, tech = compute_technical_metrics(im)
            dt_str = str(meta_dict.get("datetime") or "")
            ts = parse_exif_dt(dt_str, fmtime / 1e9)

            thumb_path = thumbs_dir / f"{path.stem}.jpg"
            if not thumb_path.exists() or not use_cache:
                t_im = im.copy()
                t_im.thumbnail((420, 420), Image.Resampling.BILINEAR)
                t_im.save(thumb_path, quality=82)

            pm = PhotoMeta(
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
            cache_rec = {
                "filename": path.name,
                "size": fsize,
                "mtime_ns": fmtime,
                "timestamp": ts,
                "datetime_str": dt_str,
                "orientation": pm.orientation,
                "focal_mm": pm.focal_mm,
                "f_number": pm.f_number,
                "exposure_s": pm.exposure_s,
                "iso": pm.iso,
                "dhash": dh,
                "sharpness": sharp,
                "exposure_score": exp_s,
                "tonal_richness": tonal,
                "tech_score": tech,
            }
            return pm, cache_rec
        except Exception as e:
            print(f"  [warn] skipped {path.name}: {e}", file=sys.stderr)
            return None

    new_records: list[dict[str, Any]] = []
    if to_scan:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(process_one, to_scan), 1):
                if res is not None:
                    pm, rec = res
                    results.append(pm)
                    new_records.append(rec)
                if i % 100 == 0 or i == len(to_scan):
                    print(f"  scanned {i}/{len(to_scan)} ({time.time() - t0:.1f}s)", flush=True)

    if new_records:
        for rec in new_records:
            cached[rec["filename"]] = rec
        tmp_cache = meta_cache_path.with_suffix(".jsonl.tmp")
        with open(tmp_cache, "w", encoding="utf-8") as f:
            for rec in cached.values():
                f.write(json.dumps(rec) + "\n")
        tmp_cache.replace(meta_cache_path)

    results.sort(key=lambda m: (m.timestamp, m.filename))
    return results


def cluster_bursts(
    photos: list[PhotoMeta],
    burst_window_s: float = 6.0,
) -> tuple[list[PhotoMeta], dict[int, list[PhotoMeta]]]:
    """Group consecutive bursts / near-duplicates and pick the sharpest frame per burst.

    Also returns `burst_map` (`burst_id -> all frames in burst`) so shortlisted bursts
    can be re-opened in Stage 3 to pick the best expression / decisive moment.
    """
    if not photos:
        return [], {}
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
    burst_map: dict[int, list[PhotoMeta]] = {}
    for bid, group in enumerate(clusters):
        best = max(group, key=lambda m: m.tech_score)
        best.burst_id = bid
        best.burst_size = len(group)
        for member in group:
            member.burst_id = bid
            member.burst_size = len(group)
        winners.append(best)
        burst_map[bid] = group

    print(
        f"[Stage 1] Burst clustering: {len(photos)} photos -> {len(winners)} distinct moments "
        f"(eliminated {len(photos) - len(winners)} burst/dup frames)",
        flush=True,
    )
    return winners, burst_map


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

CULL_SYSTEM_PROMPT = """You are a senior Magnum Photos / editorial portrait & travel photo editor culling a shoot contact sheet.
You are shown a labeled 4x4 contact sheet where each tile has an integer ID `[0]`..`[15]`, filename, focal/aperture, and burst count `xN` (higher `xN` means the photographer intentionally worked that moment).

For EVERY tile ID on the sheet, evaluate its editorial keeper potential (1.0 - 10.0) and tag its genre (`portrait`, `street`, `landscape`, `night`, `architecture`, `detail`, `skip`):
- 8.5 - 10.0: Standout hero frame — compelling light/atmosphere, strong composition, genuine emotion/story, high editorial grading potential. For portraits, the subject/model MUST look genuinely great (flattering angle, natural confident expression, open eyes, flattering facial light).
- 7.0 - 8.4: Strong keeper — solid light and framing, worth high-res review.
- 5.0 - 6.9: Mediocre snapshot — flat light, cluttered background, awkward framing, ordinary subject, OR a portrait where the model's expression/pose/face angle is awkward or unflattering (even if the bokeh is nice).
- 1.0 - 4.9: Reject (`skip`) — accidental shot, blurry, backs of heads (unless dramatic silhouette/story), messy food/table snap, uninspiring wall/floor, closed eyes/bad expression, or redundant angle.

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


def extract_subject_zoom_inset(im: Image.Image, inset_size: int = 190) -> Image.Image:
    """Crop a native 1:1 patch around the subject's face/eyes in the upper-center zone.

    Combines Laplacian sharpness with a fast YCbCr skin-tone chrominance mask so the
    crop locks onto faces instead of high-frequency branches, signs, or specular bokeh.
    """
    w, h = im.size
    if min(w, h) < inset_size:
        return im.resize((inset_size, inset_size), Image.Resampling.LANCZOS)

    scale = 360.0 / max(w, h)
    small = im.resize((max(48, int(w * scale)), max(48, int(h * scale))), Image.Resampling.BILINEAR)
    sw, sh = small.size
    lap = small.convert("L").filter(LAPLACIAN_KERNEL)
    ycbcr = small.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    y_bytes, cb_bytes, cr_bytes = y_ch.tobytes(), cb_ch.tobytes(), cr_ch.tobytes()

    # Build binary skin-tone probability map (covers broad lighting & skin tones)
    skin_bytes = bytes(
        255 if (y > 35 and 77 <= cb <= 129 and 132 <= cr <= 176) else 0
        for y, cb, cr in zip(y_bytes, cb_bytes, cr_bytes)
    )
    skin_im = Image.frombytes("L", (sw, sh), skin_bytes)

    grid = 8
    tw = max(1, sw // grid)
    th = max(1, sh // grid)
    best_skin_score = -1.0
    best_skin_xy: tuple[int, int] | None = None
    best_sharp_score = -1.0
    best_sharp_xy = (w // 2, int(h * 0.34))

    for r in range(grid):
        cy_frac = (r + 0.5) / grid
        if not (0.10 <= cy_frac <= 0.58):
            continue
        for c in range(grid):
            cx_frac = (c + 0.5) / grid
            if not (0.15 <= cx_frac <= 0.85):
                continue
            x0, y0 = c * tw, r * th
            x1 = sw if c == grid - 1 else (c + 1) * tw
            y1 = sh if r == grid - 1 else (r + 1) * th
            box = (x0, y0, x1, y1)
            sharp_v = ImageStat.Stat(lap.crop(box)).var[0]
            skin_frac = ImageStat.Stat(skin_im.crop(box)).mean[0] / 255.0
            prior = 1.0 - 0.30 * abs(cx_frac - 0.5) - 0.35 * abs(cy_frac - 0.30)

            s_score = sharp_v * prior
            if s_score > best_sharp_score:
                best_sharp_score = s_score
                best_sharp_xy = (int(cx_frac * w), int(cy_frac * h))

            # Prefer tiles that clearly contain a face/skin AND crisp eye/feature detail
            if skin_frac >= 0.06:
                face_score = (min(skin_frac, 0.55) ** 1.2) * math.log1p(sharp_v) * prior
                if face_score > best_skin_score:
                    best_skin_score = face_score
                    best_skin_xy = (int(cx_frac * w), int(cy_frac * h))

    best_cx, best_cy = best_skin_xy if best_skin_xy is not None else best_sharp_xy

    # Crop a native patch sized to comfortably frame a full face + eyes
    crop_side = min(min(w, h), max(inset_size, int(min(w, h) * 0.28)))
    half = crop_side // 2
    x0 = max(0, min(w - crop_side, best_cx - half))
    y0 = max(0, min(h - crop_side, best_cy - half))
    patch = im.crop((x0, y0, x0 + crop_side, y0 + crop_side))
    if patch.size != (inset_size, inset_size):
        patch = patch.resize((inset_size, inset_size), Image.Resampling.LANCZOS)
    return patch


def build_contact_sheet(
    items: list[PhotoMeta],
    thumbs_dir: Path,
    out_path: Path,
    cols: int = 4,
    tile_w: int = 420,
    tile_h: int = 315,
    high_res: bool = False,
    portrait_zoom: bool = False,
    custom_labels: list[str] | None = None,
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

        inset: Image.Image | None = None
        if high_res and portrait_zoom and m.genre in ("portrait", "street"):
            inset_sz = max(140, min(200, tile_h // 3))
            inset = extract_subject_zoom_inset(im, inset_size=inset_sz)

        im_fit = im.copy()
        im_fit.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS if high_res else Image.Resampling.BILINEAR)
        tile = Image.new("RGB", (tile_w, tile_h + bar_h), (22, 22, 22))
        tile.paste(im_fit, ((tile_w - im_fit.width) // 2, (tile_h - im_fit.height) // 2))

        draw = ImageDraw.Draw(tile)
        if inset is not None:
            pad = 6
            ix = tile_w - inset.width - pad
            iy = tile_h - inset.height - pad
            draw.rectangle([ix - 2, iy - 2, ix + inset.width + 1, iy + inset.height + 1], outline=(245, 215, 110), width=2)
            tile.paste(inset, (ix, iy))
            draw.rectangle([ix, iy, ix + 44, iy + 15], fill=(10, 10, 10))
            draw.text((ix + 4, iy + 2), "1:1", fill=(245, 215, 110))

        draw.rectangle([0, tile_h, tile_w, tile_h + bar_h], fill=(10, 10, 10))
        if custom_labels and i < len(custom_labels):
            label = custom_labels[i]
        else:
            exif_tag = f"{int(m.focal_mm)}mm f/{m.f_number}" if m.focal_mm else ""
            burst_tag = f" x{m.burst_size}" if m.burst_size > 1 else ""
            label = f"[{i}] {Path(m.filename).stem} {exif_tag}{burst_tag}"
        draw.text((8, tile_h + 7), label[:64], fill=(245, 245, 245))
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * tile_w, r * (tile_h + bar_h)))
    sheet.save(out_path, quality=88)
    return out_path


def run_contact_sheet_culling(
    candidates: list[PhotoMeta],
    cache_dir: Path,
    work_dir: Path,
    flow: str,
    model: str,
    no_select_strip: bytes | None = None,
) -> list[PhotoMeta]:
    thumbs_dir = cache_dir / "thumbs_420"
    sheets_dir = work_dir / "cull_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    chunks = [candidates[i : i + 16] for i in range(0, len(candidates), 16)]
    print(f"[Stage 2] Vision culling {len(candidates)} candidates across {len(chunks)} contact sheet(s)...", flush=True)

    flow_hint = ""
    if flow == "portraits":
        flow_hint = "\nUSER FLOW PREFERENCE: Prioritize **portraits & human moments** (score pure empty landscapes <= 6.0)."
    elif flow == "landscapes":
        flow_hint = "\nUSER FLOW PREFERENCE: Prioritize **landscapes, street, architecture & atmospheric travel scenes** (score posed portraits <= 6.0)."

    ns_b64 = base64.b64encode(no_select_strip).decode("ascii") if no_select_strip else None

    def cull_sheet(args_tuple: tuple[int, list[PhotoMeta]]) -> None:
        idx, chunk = args_tuple
        sheet_path = sheets_dir / f"sheet_{idx:02d}.jpg"
        build_contact_sheet(chunk, thumbs_dir, sheet_path, cols=4, tile_w=420, tile_h=315, high_res=False)
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        user_parts: list[dict[str, Any]] = []
        if ns_b64:
            user_parts.extend([
                {"text": "NO-SELECT PEOPLE EXCLUSION (MANDATORY): If ANY tile on the contact sheet features ANY person shown in this reference strip, you MUST immediately reject it with genre='skip', score=1.0, note='no-select person'."},
                {"inlineData": {"mimeType": "image/jpeg", "data": ns_b64}},
            ])
        user_parts.extend([
            {"text": f"Contact sheet {idx + 1}/{len(chunks)} containing {len(chunk)} frames ([0]..[{len(chunk)-1}]).{flow_hint}"},
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
        ])
        res = call_gemini_json(CULL_SYSTEM_PROMPT + load_taste_profile(), user_parts, model=model, thinking_level="LOW")
        for f_item in res.get("frames") or []:
            fid = int(f_item.get("id", -1))
            if 0 <= fid < len(chunk):
                chunk[fid].cull_score = round(float(f_item.get("score", 0.0)), 2)
                chunk[fid].genre = str(f_item.get("genre") or "other").lower()
                chunk[fid].cull_note = str(f_item.get("note") or "")

    with ThreadPoolExecutor(max_workers=min(12, len(chunks))) as ex:
        list(ex.map(cull_sheet, enumerate(chunks)))

    candidates.sort(key=lambda m: (m.cull_score, m.tech_score), reverse=True)
    return candidates


# ---------------------------------------------------------------------------
# Stage 2.5: Burst Re-Opening (Pick Most Flattering / Decisive Frame in Burst)
# ---------------------------------------------------------------------------

BURST_PICK_SYSTEM_PROMPT = """You are a senior portrait & editorial photo editor choosing the SINGLE BEST frame from a rapid burst of the same moment.
Each tile `[0]`..`[k]` is a different take from the same burst. Portrait/street tiles include a yellow-bordered `1:1` native-resolution zoom inset in the bottom-right corner so you can inspect eyes, focus, and micro-expressions directly.

Selection priority:
1. **If a person/model is the subject (PORTRAIT PRIORITY):** Pick the frame where the model looks **MOST FLATTERING & MAGNETIC** — the one they would genuinely love as their profile/magazine photo:
   - Natural, relaxed, confident, or charming expression (NEVER mid-speech, tense mouth, awkward smirk, or blank/vacant stare)
   - Both eyes fully open, expressive, and tack-sharp with catchlights (REJECT half-blinks, squinting, or soft eyes)
   - Most flattering facial angle, jawline, neck, and posture/hand placement
   - Clean hair (not slashing awkwardly across eyes/mouth) and cleanest light on the face
2. **If street/action/landscape:** Pick the sharpest decisive moment, best stride/gesture timing, and cleanest subject separation from background clutter.

Return ONLY valid JSON:
{
  "best_id": 0,
  "reason": "short 8-14 word reason why this take beats the others"
}"""


def pick_burst_representatives(members: list[PhotoMeta], max_frames: int = 6) -> list[PhotoMeta]:
    """Select up to max_frames from a burst spanning timeline + sharpest takes."""
    if len(members) <= max_frames:
        return list(members)
    ordered = sorted(members, key=lambda m: (m.timestamp, m.filename))
    # Always include the sharpest frame + evenly spaced takes across the burst timeline
    best_sharp = max(ordered, key=lambda m: m.tech_score)
    chosen: list[PhotoMeta] = []
    step = (len(ordered) - 1) / (max_frames - 1)
    for i in range(max_frames):
        cand = ordered[round(i * step)]
        if cand not in chosen:
            chosen.append(cand)
    if best_sharp not in chosen:
        chosen[-1] = best_sharp
    chosen.sort(key=lambda m: (m.timestamp, m.filename))
    return chosen


def reopen_shortlisted_bursts(
    shortlist: list[PhotoMeta],
    burst_map: dict[int, list[PhotoMeta]],
    cache_dir: Path,
    work_dir: Path,
    model: str,
) -> list[PhotoMeta]:
    """Re-open shortlisted bursts (>1 frame) so Vision picks the best expression/moment."""
    to_reopen = [
        (idx, m) for idx, m in enumerate(shortlist)
        if m.burst_id in burst_map and len(burst_map[m.burst_id]) > 1
    ]
    if not to_reopen:
        return shortlist

    sheets_dir = work_dir / "burst_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[Stage 2.5] Re-opening {len(to_reopen)} shortlisted burst(s) to pick best expression/timing...",
        flush=True,
    )

    updated = list(shortlist)
    swaps = 0

    def inspect_burst(item: tuple[int, PhotoMeta]) -> tuple[int, PhotoMeta, str]:
        s_idx, winner = item
        reps = pick_burst_representatives(burst_map[winner.burst_id], max_frames=6)
        if len(reps) <= 1:
            return s_idx, winner, ""
        # Propagate genre so portrait_zoom triggers on portrait/street bursts
        for r in reps:
            r.genre = winner.genre
        cols = 2 if len(reps) <= 4 else 3
        sheet_path = sheets_dir / f"burst_{winner.burst_id:04d}.jpg"
        build_contact_sheet(
            reps,
            cache_dir / "thumbs_420",
            sheet_path,
            cols=cols,
            tile_w=720,
            tile_h=540,
            high_res=True,
            portrait_zoom=(winner.genre in ("portrait", "street")),
        )
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        meta_lines = [
            f"[{i}] {m.filename} | t={m.datetime_str} | tech={m.tech_score}"
            for i, m in enumerate(reps)
        ]
        user_parts = [
            {
                "text": (
                    f"Burst comparison ({len(reps)} takes from a {winner.burst_size}-shot {winner.genre} burst):\n"
                    + "\n".join(meta_lines)
                )
            },
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
        ]
        try:
            res = call_gemini_json(BURST_PICK_SYSTEM_PROMPT + load_taste_profile(), user_parts, model=model, thinking_level="LOW")
            best_id = int(res.get("best_id", -1))
            reason = str(res.get("reason") or "")
            if 0 <= best_id < len(reps):
                picked = reps[best_id]
                picked.cull_score = winner.cull_score
                picked.genre = winner.genre
                picked.cull_note = winner.cull_note
                return s_idx, picked, reason
        except Exception as e:
            print(f"  [warn] burst reopen failed for {winner.filename}: {e}", file=sys.stderr)
        return s_idx, winner, ""

    with ThreadPoolExecutor(max_workers=min(10, len(to_reopen))) as ex:
        for s_idx, picked, reason in ex.map(inspect_burst, to_reopen):
            old_name = updated[s_idx].filename
            if picked.filename != old_name:
                swaps += 1
                print(f"  [burst swap] {old_name} -> {picked.filename} ({reason})", flush=True)
            updated[s_idx] = picked

    print(f"[Stage 2.5] Burst re-opening complete ({swaps}/{len(to_reopen)} upgraded to better take).", flush=True)
    return updated


# ---------------------------------------------------------------------------
# Stage 3: High-Res Hero Verification & Portrait-Flattering Scoring
# ---------------------------------------------------------------------------

HERO_SYSTEM_PROMPT = """You are a senior Magnum / Vogue editorial portrait & travel photo editor making final hero selections from a high-resolution 2x2 inspection sheet.
Portrait & street tiles include a yellow-bordered `1:1` native-resolution zoom inset in the bottom-right corner so you can inspect eye sharpness, catchlights, and facial expressions directly.

Inspect EVERY frame `[0]`..`[k]` closely for micro-flaws that thumbnails hide:
- Missed focus / soft eyes or face on portraits
- Closed eyes, half-blink, squinting, awkward mid-speech mouth, tense/uncomfortable expression, unflattering chin/neck angle, or messy hair slashing across the eyes/face
- Harsh unflattering shadows on the face (raccoon eyes, muddy skin cast, blown forehead)
- Distracting poles/trash/people cutting through the subject

Score each frame 1.0-10.0 on these dimensions:
1. `composition`: framing, balance, leading lines, negative space, decisive geometry
2. `lighting_and_mood`: quality of light, atmosphere, rim light, mist, neon, golden hour
3. `story_and_emotion`: for portraits/street, human connection, candid timing & narrative pull; for landscapes/travel/architecture/night, **sense of place, atmospheric awe, cinematic Kohki Yamaguchi film-still mood & emotional resonance** (score 9.0-10.0 readily for breathtaking atmospheric travel/landscape frames — NEVER penalize for lacking a human face!)
4. `technical_execution`: true sharpness on subject/eyes (or crisp depth/micro-detail on landscapes), clean focus, salvageable exposure
5. `grading_potential`: how dramatically this frame will shine with editorial film color grading
6. `subject_flattery` (REQUIRED when a person/model is the primary subject; MUST be `null` for `landscape`, `architecture`, `night`, `detail`, or wide travel/street scenes where a person is only a small scale figure):
   - Ask: **Does the model genuinely look GREAT here — would they be thrilled to share this photo of themselves?**
   - 9.0-10.0: Magnetic, effortlessly flattering angle/jawline, radiant/relaxed/confident expression, open expressive eyes with catchlights, flattering light on skin, graceful posture & hands.
   - 7.5-8.9: Good, natural, flattering look with minor imperfections.
   - 5.0-7.4: Slightly awkward expression, tense smile, flat/unflattering facial angle, slight squint, or unappealing facial shadows.
   - 1.0-4.9: Unflattering — mid-blink, mid-talk, double chin, harsh face shadow, stray hair blocking eye, or awkward pose. Be STRICT here even if the background bokeh is gorgeous!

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
        "grading_potential": 9.0,
        "subject_flattery": 8.9
      },
      "micro_flaws": ["optional concise flaw if any"],
      "verdict": "1 crisp sentence explaining why this is or isn't a hero keeper"
    }
  ]
}"""


def run_hero_verification(
    shortlist: list[PhotoMeta],
    cache_dir: Path,
    work_dir: Path,
    model: str,
    no_select_strip: bytes | None = None,
) -> list[PhotoMeta]:
    """High-res 2x2 inspection (820px/tile + 1:1 subject insets) on shortlisted finalists."""
    sheets_dir = work_dir / "hero_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    chunks = [shortlist[i : i + 4] for i in range(0, len(shortlist), 4)]
    print(f"[Stage 3] High-res hero verification on {len(shortlist)} finalists ({len(chunks)} 2x2 sheets)...", flush=True)
    ns_b64 = base64.b64encode(no_select_strip).decode("ascii") if no_select_strip else None

    def inspect_chunk(args_tuple: tuple[int, list[PhotoMeta]]) -> None:
        idx, chunk = args_tuple
        sheet_path = sheets_dir / f"hero_{idx:02d}.jpg"
        build_contact_sheet(
            chunk,
            cache_dir / "thumbs_420",
            sheet_path,
            cols=2,
            tile_w=820,
            tile_h=620,
            high_res=True,
            portrait_zoom=True,
        )
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        meta_lines = [
            f"[{i}] {m.filename} [{m.genre}] | {int(m.focal_mm)}mm f/{m.f_number} ISO {m.iso} | burst x{m.burst_size} | tech={m.tech_score}"
            for i, m in enumerate(chunk)
        ]
        user_parts: list[dict[str, Any]] = []
        if ns_b64:
            user_parts.extend([
                {"text": "NO-SELECT PEOPLE EXCLUSION (MANDATORY): If ANY finalist features ANY person shown in this reference strip, score ALL dimensions 1.0 and add 'no-select person' to micro_flaws so it is strictly excluded."},
                {"inlineData": {"mimeType": "image/jpeg", "data": ns_b64}},
            ])
        user_parts.extend([
            {"text": "High-res 2x2 finalist inspection sheet:\n" + "\n".join(meta_lines)},
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
        ])
        res = call_gemini_json(HERO_SYSTEM_PROMPT + load_taste_profile(), user_parts, model=model, thinking_level="MEDIUM")
        for f_item in res.get("frames") or []:
            fid = int(f_item.get("id", -1))
            if 0 <= fid < len(chunk):
                sc = f_item.get("scores") or {}
                dims = {k: round(float(v), 2) for k, v in sc.items() if isinstance(v, (int, float))}
                chunk[fid].hero_scores = dims
                if dims:
                    flattery = dims.get("subject_flattery")
                    genre = chunk[fid].genre
                    if flattery is not None and flattery > 0 and genre == "portrait":
                        # For portraits, how good the model looks is the #1 weighted signal (30%)
                        avg = (
                            0.30 * flattery
                            + 0.18 * dims.get("composition", 7.0)
                            + 0.18 * dims.get("lighting_and_mood", 7.0)
                            + 0.14 * dims.get("story_and_emotion", 7.0)
                            + 0.10 * dims.get("technical_execution", 7.0)
                            + 0.10 * dims.get("grading_potential", 7.0)
                        )
                        # Hard gate: an unflattering model photo cannot be rescued by nice bokeh
                        if flattery < 6.8:
                            avg = min(avg, flattery + 0.45)
                    elif flattery is not None and flattery > 0 and genre == "street":
                        # Candid street with a featured person: moderate flattery weight (15%)
                        avg = (
                            0.15 * flattery
                            + 0.22 * dims.get("composition", 7.0)
                            + 0.22 * dims.get("lighting_and_mood", 7.0)
                            + 0.16 * dims.get("story_and_emotion", 7.0)
                            + 0.12 * dims.get("technical_execution", 7.0)
                            + 0.13 * dims.get("grading_potential", 7.0)
                        )
                    else:
                        # Pure landscape, architecture, night, detail, or wide travel scale-figure
                        avg = (
                            0.26 * dims.get("composition", 7.0)
                            + 0.26 * dims.get("lighting_and_mood", 7.0)
                            + 0.20 * dims.get("story_and_emotion", 7.0)
                            + 0.12 * dims.get("technical_execution", 7.0)
                            + 0.16 * dims.get("grading_potential", 7.0)
                        )
                    chunk[fid].hero_total = round(avg, 2)
                chunk[fid].micro_flaws = [str(x) for x in (f_item.get("micro_flaws") or [])]
                chunk[fid].hero_verdict = str(f_item.get("verdict") or "")

    with ThreadPoolExecutor(max_workers=min(10, len(chunks))) as ex:
        list(ex.map(inspect_chunk, enumerate(chunks)))

    return shortlist


# ---------------------------------------------------------------------------
# Stage 3.5: Set-Level Curator (Eliminates Near-Duplicates & Balances Set)
# ---------------------------------------------------------------------------

SET_CURATOR_SYSTEM_PROMPT = """You are a senior magazine photo editor making the FINAL set selection from a contact sheet of verified finalists.
Your job is to choose the exact target number of heroes (`top_n`) that form the strongest, most cohesive, **100% non-redundant** set.

CRITICAL RULES:
1. **ZERO NEAR-DUPLICATES (CROSS-ORIENTATION & SAME-SCENE):** Never pick two photos of the same person in the same outfit at the same location/scene, AND never pick horizontal + vertical twins of the exact same street corner, intersection, or landmark (even if shot seconds apart at different focal lengths or orientations). For architectural/landmark walks (e.g., foggy skyscrapers or The Vessel), keep at most **1–2 genuinely distinct compositions** of the same landmark — NEVER 3–4 variations of the same foggy tower motif. When two finalists are from the same scene, pick ONLY the single strongest one (and for portraits, ALWAYS prefer higher `subject_flattery`).
2. **Respect editorial quality:** Favor higher `hero` scores and higher `flat` (model flattery) scores on portraits. Never drop a 9.0+ standout just for forced variety, but DO swap out weaker duplicates for strong distinct moments.
3. **Respect the requested flow** (`all`, `portraits`, or `landscapes`) and balance lighting moods, locations, and focal lengths across the set.

Return ONLY valid JSON:
{
  "selected_ids": [0, 2, 5, ...],
  "dropped_duplicates": ["optional short note on any near-duplicate pair resolved"]
}"""


def curate_final_set(
    finalists: list[PhotoMeta],
    top_n: int,
    flow: str,
    cache_dir: Path,
    work_dir: Path,
    model: str,
) -> list[PhotoMeta]:
    """1-call set-level Vision curator over all verified finalists, with deterministic fallback."""
    pool = [m for m in finalists if m.hero_total > 0 and m.genre != "skip"]
    if flow == "portraits":
        p_pool = [m for m in pool if m.genre == "portrait"]
        if len(p_pool) >= top_n:
            pool = p_pool
    elif flow == "landscapes":
        pool = [m for m in pool if m.genre != "portrait"]

    pool.sort(key=lambda m: m.hero_total, reverse=True)
    if len(pool) <= top_n:
        return pool

    # Cap review sheet at 25 finalists max so tiles remain crisp
    review_pool = pool[:25]
    cols = 4 if len(review_pool) <= 16 else 5
    sheet_path = work_dir / "finalist_set_sheet.jpg"
    labels = []
    meta_lines = []
    for i, m in enumerate(review_pool):
        fl = m.hero_scores.get("subject_flattery")
        fl_tag = f" fl={fl:.1f}" if fl is not None else ""
        labels.append(f"[{i}] {Path(m.filename).stem} {m.hero_total:.2f}{fl_tag}")
        flaw_txt = f" | flaws: {', '.join(m.micro_flaws)}" if m.micro_flaws else ""
        meta_lines.append(
            f"[{i}] {m.filename} [{m.genre}] hero={m.hero_total:.2f}{fl_tag} | {m.datetime_str} | {int(m.focal_mm)}mm f/{m.f_number}{flaw_txt}"
        )

    build_contact_sheet(
        review_pool,
        cache_dir / "thumbs_420",
        sheet_path,
        cols=cols,
        tile_w=420,
        tile_h=315,
        high_res=False,
        custom_labels=labels,
    )
    print(f"[Stage 3.5] Set-level curation over {len(review_pool)} finalists -> picking {top_n} non-redundant heroes...", flush=True)

    try:
        b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        user_parts = [
            {
                "text": (
                    f"Select exactly {top_n} non-redundant hero IDs from these {len(review_pool)} finalists "
                    f"(flow='{flow}'):\n" + "\n".join(meta_lines)
                )
            },
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
        ]
        res = call_gemini_json(SET_CURATOR_SYSTEM_PROMPT + load_taste_profile(), user_parts, model=model, thinking_level="MEDIUM")
        raw_ids = res.get("selected_ids") or []
        seen: set[int] = set()
        chosen: list[PhotoMeta] = []
        for rid in raw_ids:
            idx = int(rid)
            if 0 <= idx < len(review_pool) and idx not in seen:
                seen.add(idx)
                chosen.append(review_pool[idx])
                if len(chosen) == top_n:
                    break

        for note in res.get("dropped_duplicates") or []:
            print(f"  [set dedup] {note}", flush=True)

        # Top up cleanly if the model returned fewer than top_n
        if len(chosen) < top_n:
            fallback = select_diverse_heroes(
                [m for m in pool if m not in chosen],
                top_n=top_n - len(chosen),
                flow=flow,
            )
            chosen.extend(fallback)

        chosen.sort(key=lambda m: m.hero_total, reverse=True)
        return chosen[:top_n]
    except Exception as e:
        print(f"  [warn] set-level curation failed ({e}); falling back to deterministic MMR.", flush=True)
        return select_diverse_heroes(pool, top_n=top_n, flow=flow)


def select_diverse_heroes(finalists: list[PhotoMeta], top_n: int, flow: str) -> list[PhotoMeta]:
    """Greedy diversity-aware selection (visual uniqueness + temporal spread + genre balance)."""
    pool = [m for m in finalists if m.hero_total > 0 and m.genre != "skip"]
    if flow == "portraits":
        p_pool = [m for m in pool if m.genre == "portrait"]
        if len(p_pool) >= top_n:
            pool = p_pool
    elif flow == "landscapes":
        pool = [m for m in pool if m.genre != "portrait"]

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
    """Write or safely merge Adobe XMP sidecar star rating without wiping existing edits."""
    xmp_path = raw_path.with_suffix(".xmp")
    if xmp_path.is_file():
        existing = xmp_path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r'xmp:Rating="[^"]*"', existing):
            updated = re.sub(r'xmp:Rating="[^"]*"', f'xmp:Rating="{rating}"', existing, count=1)
        elif "<rdf:Description" in existing:
            updated = existing.replace(
                "<rdf:Description",
                f'<rdf:Description xmp:Rating="{rating}"',
                1,
            )
        else:
            updated = existing
        xmp_path.write_text(updated, encoding="utf-8")
        return xmp_path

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
    parser.add_argument("--max-candidates", type=int, default=256, help="Max burst winners sent to Stage 2 culling (default: 256)")
    parser.add_argument("--burst-window", type=float, default=6.0, help="Seconds window for burst grouping (default: 6.0)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel I/O workers for Stage 1 scan (default: 12)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Fast Stage 2 cull model (default: {DEFAULT_MODEL})")
    parser.add_argument("--hero-model", default=DEFAULT_HERO_MODEL, help=f"Frontier Stage 3/3.5 hero judge model (default: {DEFAULT_HERO_MODEL})")
    parser.add_argument("--write-xmp", action="store_true", help="Write 5-star .xmp sidecars next to winning RAWs")
    parser.add_argument("--exclude-json", type=Path, default=None, help="Exclude filenames/hashes already picked in a prior selected.json")
    parser.add_argument("--no-cache", action="store_true", help="Bypass persistent Stage 1 scan cache")
    parser.add_argument("--no-burst-reopen", action="store_true", help="Skip Stage 2.5 burst re-opening")
    parser.add_argument("--no-select-dir", type=Path, default=None, help="Directory of reference portraits of people to exclude (default: ~/.config/shibori/no_select)")
    parser.add_argument("--min-score", type=float, default=8.5, help="Strict minimum Stage 3 hero score required to select a photo (default: 8.5; returns 0 if none qualify)")
    args = parser.parse_args()

    if not args.shoot_dir.is_dir():
        print(f"Error: directory not found: {args.shoot_dir}", file=sys.stderr)
        sys.exit(1)

    t_start = time.time()
    out_dir = args.out_dir.resolve()
    work_dir = out_dir / "cache"
    cache_dir = work_dir if args.no_cache else get_persistent_cache_dir(args.shoot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    photos = scan_shoot(
        args.shoot_dir,
        cache_dir,
        max_scan=args.max_scan,
        workers=args.workers,
        use_cache=not args.no_cache,
    )
    if not photos:
        print("No supported photos found.", file=sys.stderr)
        sys.exit(1)
    winners, burst_map = cluster_bursts(photos, burst_window_s=args.burst_window)
    no_select_strip, blocked_files, ns_count = load_no_select_bundle(args.no_select_dir)
    if ns_count or blocked_files:
        print(f"[No-Select] Loaded {ns_count} reference person(s) & {len(blocked_files)} blocked filename(s)", flush=True)
    if blocked_files:
        winners = [m for m in winners if m.filename not in blocked_files]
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

    culled = run_contact_sheet_culling(
        candidates, cache_dir, work_dir, flow=args.flow, model=args.model, no_select_strip=no_select_strip
    )
    shortlist_n = min(len(culled), max(args.top * 2, 16))
    shortlist = [
        m for m in culled
        if m.genre != "skip"
        and m.cull_score >= 6.8
        and (args.flow != "landscapes" or m.genre != "portrait")
        and (args.flow != "portraits" or m.genre == "portrait")
    ][:shortlist_n]

    if shortlist:
        if not args.no_burst_reopen:
            shortlist = reopen_shortlisted_bursts(shortlist, burst_map, cache_dir, work_dir, model=args.model)

        verified = run_hero_verification(
            shortlist, cache_dir, work_dir, model=args.hero_model, no_select_strip=no_select_strip
        )
        before_gate = len(verified)
        verified = [
            m for m in verified
            if m.hero_total >= args.min_score and not any("no-select" in fl.lower() for fl in m.micro_flaws)
        ]
        print(
            f"[Quality Gate] {len(verified)}/{before_gate} finalists met min_score >= {args.min_score:.1f}",
            flush=True,
        )
    else:
        verified = []

    if verified:
        heroes = curate_final_set(
            verified,
            top_n=min(args.top, len(verified)),
            flow=args.flow,
            cache_dir=cache_dir,
            work_dir=work_dir,
            model=args.hero_model,
        )
        heroes = [h for h in heroes if h.hero_total >= args.min_score]
    else:
        heroes = []

    hero_sheet: Path | None = None
    if heroes:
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
        "min_score": args.min_score,
        "selected_count": len(heroes),
        "flow": args.flow,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "hero_sheet": str(hero_sheet) if hero_sheet else None,
        "heroes": [asdict(h) for h in heroes],
    }
    report_path = out_dir / "selected.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not heroes:
        print(f"\n=== 0 HEROES SELECTED (no photos met min_score >= {args.min_score:.1f}) ({report['elapsed_seconds']}s) ===", flush=True)
    else:
        print(f"\n=== SELECTED TOP {len(heroes)} HEROES (min_score >= {args.min_score:.1f}, {report['elapsed_seconds']}s) ===", flush=True)
    for rank, h in enumerate(heroes, 1):
        flaw_str = f" | flaws: {', '.join(h.micro_flaws)}" if h.micro_flaws else ""
        fl = h.hero_scores.get("subject_flattery")
        fl_str = f", flat={fl:.1f}" if fl is not None else ""
        print(
            f"  #{rank} {h.filename} [{h.genre}] hero={h.hero_total:.2f}/10 "
            f"(cull={h.cull_score}{fl_str}, tech={h.tech_score}, burst=x{h.burst_size}) — {h.hero_verdict}{flaw_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
