# shibori (絞り)

**Fast, intelligent 3-stage AI RAW photo selector & culler.**

In Japanese photography, *shibori* (絞り) means both **aperture** and **narrowing down**. `shibori` narrows thousands of Sony `.ARW` (and other RAW/JPEG) files from a trip or shoot down to the sharpest, most compelling, visually diverse hero keepers — in seconds, even over a NAS.

---

## Why `shibori`?

- **270× Less NAS I/O:** Reads *only* TIFF EXIF headers + the embedded `1616×1080` JPEG preview via `seek()` (~220 KB per `.ARW` instead of 60 MB), scanning **20+ RAWs/sec over SMB**.
- **Zero-Cost Local Burst Intelligence:** Groups rapid bursts and near-duplicates using capture timestamps + 64-bit perceptual dHash, keeps the sharpest/best-exposed take per moment (center-weighted Laplacian sharpness), and uses `burst_size` as a photographer-intent signal.
- **Contact-Sheet Vision Culling:** Stitches burst winners into labeled 4×4 sheets (16 frames per API call) so Gemini Vision culls hundreds of frames cleanly at minimal token cost.
- **High-Res Hero Verification & Diversity:** Inspects shortlisted finalists in high-res 2×2 sheets to catch micro-flaws (closed eyes, soft focus, diffraction, edge distractions), then greedily selects top N heroes enforcing visual uniqueness, time spread, and portrait/landscape balance.
- **Lightroom & `koma` Ready:** Optionally writes non-destructive Adobe `.xmp` 5-star sidecars (`--write-xmp`) next to winning RAWs.

---

## Install

```bash
git clone https://github.com/zbw182/shibori.git
cd shibori
pip install -e .
```

Set your Gemini API key:

```bash
export GEMINI_API_KEY="your-key-here"
# or save it in ~/.config/shibori/.env
```

*(Optional: install [rawcat](https://github.com/zbw182/rawcat) for non-Sony RAW formats like `.CR3`, `.NEF`, `.RAF`, `.DNG`.)*

---

## Usage

```bash
# Pick top 8 diverse heroes from a shoot folder
shibori /path/to/shoot/RAWS -o ./out --top 8

# Portrait-focused or landscape/street-focused culling
shibori /path/to/shoot/RAWS --top 10 --flow portraits
shibori /path/to/shoot/RAWS --top 10 --flow landscapes

# Write 5-star .xmp sidecars next to selected RAWs (Lightroom / koma compatible)
shibori /path/to/shoot/RAWS --top 12 --write-xmp

# Fast sweep on massive 3,000+ RAW folders
shibori /mnt/z/Shoots/2026_01_15_asia_trip/RAWS --max-scan 400 --max-candidates 96 --top 10
```

## Outputs

- `heroes_contact_sheet.jpg` — Labeled high-res contact sheet of the final hero picks.
- `selected.json` — Full ranked JSON with 5-dimension editorial scores, EXIF metadata, sharpness/exposure metrics, burst sizes, micro-flaws, and curator verdicts.
- `*.xmp` *(optional, with `--write-xmp`)* — Non-destructive 5-star rating sidecars.

## Related Tools

- **[autolab](https://github.com/zbw182/autolab)** — Pure-Rust scene-referred Sony `.ARW` darkroom & AI auto-grader.
- **[koma](https://github.com/zbw182/koma)** — Fast RAW photo culling app.
- **[rawcat](https://github.com/zbw182/rawcat)** — Fast terminal RAW image viewer for Kitty over SSH & tmux.
