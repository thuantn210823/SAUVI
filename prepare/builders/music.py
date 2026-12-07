# -*- coding: utf-8 -*-
"""Music audio of SAUVI: sources, downloaders, and builders.

Music file names are not the hash of their content (unlike speech), so every entry of
music_audio_source_mapping.jsonl carries the expected SHA-256 hash to verify against.
Entry examples:

  {"audio": "audio_c4c4...wav", "source": "vntm", "item": "VNTM3/cheo/Cheo.114.wav",
   "sha256": "...", "build": {"copy": true}}
  {"audio": "audio_9f9a...wav", "source": "vietnamnhac", "item": "/Media/.../x.mp3",
   "sha256": "...", "build": {"ffmpeg_wav": {"list_chunk_b64": "TElTVJIAAABJTkZP..."}}}
  {"audio": "audio_zing_ZW78OFU6.wav", "source": "vietlyrics", "item": "ZW78OFU6",
   "link": "https://zingmp3.vn/...", "sha256": "...",
   "build": {"ffmpeg_wav": {"list_chunk_b64": "..."}}}       # mp3 supplied by the user
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".webm", ".aac")

MUSIC_SOURCES = {
    "vntm": {
        "name": "VNTM (Vietnam Traditional Music, 5 genres)",
        "kind": "kaggle", "ref": "homata123/vntm-for-building-model-5-genres",
        "url": "https://www.kaggle.com/datasets/homata123/vntm-for-building-model-5-genres",
        "labels": ["vntm", "vietnam traditional music"],
    },
    "vietnamnhac": {
        "name": "Vietnamese Institute for Musicology, audio documentation",
        "kind": "web", "base": "https://vienamnhac.vn",
        "url": "https://vienamnhac.vn/data-bank/audio-documentation",
        "labels": ["vietnamnhac"],
    },
    "vietlyrics": {
        "name": "VietLyrics (songs on Zing MP3; only metadata and links are public)",
        "kind": "user", "url": "https://github.com/BatmanofZuhandArrgh/VietLyrics",
        "labels": ["vietlyrics"],
    },
}


def music_source_of_label(label: str) -> str | None:
    low = (label or "").strip().lower()
    for k, s in MUSIC_SOURCES.items():
        if low == k or low in s["labels"]:
            return k
    return None


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def is_lossy(b: bytes) -> bool:
    return b[:4] == b"OggS" or b[:3] == b"ID3" or (len(b) > 1 and b[0] == 0xFF and b[1] & 0xE0 == 0xE0) \
        or b[4:8] == b"ftyp"


# ------------------------------------------------------------------------ download
def _kaggle_auth_header() -> dict:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return {"Authorization": "Bearer " + os.environ["KAGGLE_API_TOKEN"]}
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if not (user and key) and cfg.exists():
        d = json.loads(cfg.read_text())
        user, key = d.get("username"), d.get("key")
    if user and key:
        return {"Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()}
    return {}


def _get(url: str, headers: dict | None = None, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (SAUVI audio rebuild)",
                                               **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def kaggle_file(ref: str, member: str, dest: Path) -> str:
    """Download one file of a Kaggle dataset (the API returns it zipped)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "OK"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}/{urllib.parse.quote(member, safe='')}"
    err = ""
    for attempt in range(3):
        try:
            b = _get(url, _kaggle_auth_header())
            if b[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(b)) as z:
                    b = z.read(z.namelist()[0])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b)
            return "OK"
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            if "401" in err or "403" in err:
                return f"ACCESS REQUIRED: Kaggle API credentials (~/.kaggle/kaggle.json) ({err})"
            time.sleep(3 * (attempt + 1))
    return f"DOWNLOAD FAILED: {err}"


def web_file(base: str, path: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "OK"
    try:
        b = _get(base + urllib.parse.quote(path, safe="/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b)
        return "OK"
    except Exception as exc:  # noqa: BLE001
        return f"DOWNLOAD FAILED: {type(exc).__name__}: {exc}"


def local_path(src: str, item: str, data_root: Path) -> Path:
    if src == "vntm":
        return data_root / "vntm" / item
    if src == "vietnamnhac":
        return data_root / "vietnamnhac" / item.lstrip("/")
    raise ValueError(src)


def find_user_file(root: Path | None, item: str) -> Path | None:
    """VietLyrics: any audio file under root whose name contains the Zing ID."""
    if not root or not root.is_dir():
        return None
    for p in root.rglob(f"*{item}*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXT:
            return p
    return None


# --------------------------------------------------------------------------- build
def write_pcm(x: np.ndarray, sr: int, subtype: str = "PCM_16") -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def decode(b: bytes) -> tuple[np.ndarray, int]:
    import numpy as np
    import soundfile as sf
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        return x, sr
    except Exception:  # noqa: BLE001  m4a/webm/aac: fall back to ffmpeg
        import subprocess
        info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                               "stream=sample_rate,channels", "-of", "json", "pipe:0"],
                              input=b, capture_output=True, check=True).stdout
        st = json.loads(info)["streams"][0]
        sr, ch = int(st["sample_rate"]), int(st["channels"])
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "pipe:1"],
                             input=b, capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, ch), sr


def fit(x: np.ndarray, sr: int, target_sr: int, channels: int) -> np.ndarray:
    import numpy as np
    if sr != target_sr:
        import math
        import scipy.signal
        g = math.gcd(sr, target_sr)
        x = scipy.signal.resample_poly(x, target_sr // g, sr // g, axis=0).astype(np.float32)
    if x.shape[1] != channels:
        m = x.mean(axis=1, keepdims=True)
        x = m if channels == 1 else np.repeat(m, channels, axis=1)
    return x


def ffmpeg_pcm16(src_bytes: bytes) -> tuple[bytes, int, int]:
    """Decode with ffmpeg to interleaved s16le at the native rate/channels."""
    import subprocess
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                           "stream=sample_rate,channels", "-of", "json", "pipe:0"],
                          input=src_bytes, capture_output=True, check=True).stdout
    st = json.loads(info)["streams"][0]
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-map", "0:a:0",
                          "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"],
                         input=src_bytes, capture_output=True, check=True).stdout
    return pcm, int(st["sample_rate"]), int(st["channels"])


def riff_wav(pcm: bytes, sr: int, ch: int, list_chunk: bytes = b"") -> bytes:
    """RIFF/WAVE in the layout `ffmpeg -i x.mp3 out.wav` writes: fmt, [LIST], data."""
    import struct
    fmt = struct.pack("<HHIIHH", 1, ch, sr, sr * ch * 2, ch * 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + list_chunk \
        + b"data" + struct.pack("<I", len(pcm)) + pcm + (b"\0" if len(pcm) & 1 else b"")
    return b"RIFF" + struct.pack("<I", len(body)) + body


def build_one(e: dict, src_bytes: bytes) -> bytes:
    b = e["build"]
    if b.get("copy"):
        return src_bytes
    if "ffmpeg_wav" in b:
        # ffmpeg's mp3 decoder is bit-exact across versions; only the LIST/INFO
        # chunk differs, so the mapping stores that chunk from the reference file.
        c = b["ffmpeg_wav"]
        pcm, sr, ch = ffmpeg_pcm16(src_bytes)
        if c.get("pcm_bytes"):                 # ffmpeg versions differ in mp3 end padding
            pcm = pcm[:c["pcm_bytes"]]
        return riff_wav(pcm, sr, ch, base64.b64decode(c.get("list_chunk_b64", "")))
    if "excerpt" in b:
        c = b["excerpt"]
        x, sr = decode(src_bytes)
        x = fit(x, sr, c["samplerate"], c["channels"])[c["start"]:c["start"] + c["frames"]]
        return write_pcm(x if x.shape[1] > 1 else x[:, 0], c["samplerate"], c.get("subtype", "PCM_16"))
    if "decode" in b:
        c = b["decode"]
        if src_bytes[:4] == b"RIFF" and sha256(src_bytes) == e.get("sha256"):
            return src_bytes
        x, sr = decode(src_bytes)
        x = fit(x, sr, c["samplerate"], c["channels"])
        return write_pcm(x if x.shape[1] > 1 else x[:, 0], c["samplerate"], c.get("subtype", "PCM_16"))
    raise ValueError(f"unknown music build {b}")


def build_music(names: list[str], mapping: dict, data_root: Path, out_dir: Path,
                vietlyrics_root: Path | None, skip_download: bool, strict: bool, log) -> dict[str, str]:
    """Build the given music audio into out_dir; return name -> status."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for n in names:
        e = mapping[n]
        dst = out_dir / n
        if dst.exists() and sha256(dst.read_bytes()) == e.get("sha256"):
            result[n] = "ok"
            continue
        src, item = e["source"], e["item"]
        s = MUSIC_SOURCES[src]
        if s["kind"] == "user":
            p = find_user_file(vietlyrics_root, item)
            if p is None:
                result[n] = (f"not_built: {src} audio is not public; obtain the song from "
                             f"{e.get('link', s['url'])} and pass its folder with --vietlyrics-root")
                continue
        else:
            p = local_path(src, item, data_root)
            if not skip_download and not p.exists():
                st = (kaggle_file(s["ref"], item, p) if s["kind"] == "kaggle"
                      else web_file(s["base"], item, p))
                if st != "OK":
                    result[n] = f"not_built: {src} {item}: {st}"
                    continue
            if not p.exists():
                result[n] = f"not_built: {src} {item} missing in {p.parent}"
                continue
        raw = p.read_bytes()
        try:
            data = build_one(e, raw)
        except Exception as exc:  # noqa: BLE001
            result[n] = f"not_built: cannot decode {p}: {type(exc).__name__}: {exc}"
            continue
        if sha256(data) == e.get("sha256"):
            dst.write_bytes(data)
            result[n] = "ok"
        elif not strict and (is_lossy(raw) or "decode" in e["build"] or "ffmpeg_wav" in e["build"]):
            dst.write_bytes(data)
            result[n] = "ok_approx: decoded from a lossy source, differs slightly from reference hash"
        else:
            (out_dir.parent / "music_nonexact").mkdir(exist_ok=True)
            (out_dir.parent / "music_nonexact" / n).write_bytes(data)
            result[n] = "hash_mismatch"
    return result
