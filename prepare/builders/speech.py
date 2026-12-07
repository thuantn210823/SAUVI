# -*- coding: utf-8 -*-
"""Shared code for reproducing SAUVI's speech audio: the source registry,
Google Drive downloader, and beep-composition recipes used to build composite audio."""
from __future__ import annotations

import hashlib
import io
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")


@dataclass
class Source:
    key: str
    report_name: str                 # name used in paper Table 1
    ref: str                         # citation number in the paper
    kind: str                        # hf | hf_tar | gdrive | local
    url: str
    repo_id: str = ""
    patterns: list[str] = field(default_factory=list)
    splits_used: str = "test"
    report_license: str = ""
    host_license: str = ""
    access: str = "public"           # public | hf_gated | dua (not public, user supplies it)
    manifest_labels: list[str] = field(default_factory=list)
    notes: str = ""
    git_repo: str = ""               # official metadata repo, if applicable
    audio_source: str = ""           # set when the questions' audio comes from another source
    revision: str = ""               # pinned HF commit (default: main)


HF = "https://huggingface.co/datasets/"


SOURCES: list[Source] = [
    Source("gigaspeech2_vi", "GigaSpeech2-VI", "[11]", "hf_tar", HF + "speechcolab/gigaspeech2",
           "speechcolab/gigaspeech2", ["data/vi/test.tar.gz", "data/vi/test.tsv"], "test",
           "Apache-2.0", "apache-2.0", "hf_gated", ["GigaSpeech2-VI", "gigaspeech2_vi", "GigaSpeech"],
           "Vietnamese test split only. Accept terms on HF first."),
    Source("multimed_st", "MultiMed-ST", "[12]", "hf", HF + "leduckhai/MultiMed-ST",
           "leduckhai/MultiMed-ST", ["vietnamese/corrected.test-*"], "corrected.test",
           "MIT", "mit", "public", ["MultiMed-ST", "multimed_st"],
           "Audio is shared with VietMed (same recordings)."),
    Source("sentiment_reasoning", "Sentiment-Reasoning", "[13]", "hf", HF + "leduckhai/Sentiment-Reasoning",
           "leduckhai/Sentiment-Reasoning", ["data/test-*"], "test",
           "MIT", "mit", "public", ["Sentiment-Reasoning", "sentiment_reasoning"],
           "Audio is shared with VietMed (same recordings)."),
    Source("speech_massive_vi", "Speech-MASSIVE", "[14]", "hf", HF + "FBK-MT/Speech-MASSIVE-test",
           "FBK-MT/Speech-MASSIVE-test", ["vi-VN/test-*"], "test (vi-VN)",
           "CC BY-NC-SA 4.0", "cc-by-nc-sa-4.0", "hf_gated",
           ["Speech-MASSIVE vi-VN", "speech_massive_vi"], "Accept terms on HF first."),
    Source("vietmdd", "VietMDD", "[16]", "gdrive",
           "https://drive.google.com/drive/folders/1TjTluTxEB99QhGFTYFWb-vEdWXM-lyKJ",
           "", [], "test (test_fix.csv)", "None (no explicit license)",
           "(none; official GitHub repo has no LICENSE file)", "public", ["VietMDD"],
           "Official release by the authors: metadata on GitHub VietMDDDataset/VietMDD, audio on "
           "Google Drive. Unofficial mirrors are deliberately not used.",
           git_repo="https://github.com/VietMDDDataset/VietMDD"),
    Source("vietmed", "VietMed", "[17]", "hf", HF + "leduckhai/VietMed",
           "leduckhai/VietMed", ["data/test-*"], "test",
           "MIT", "mit", "public", ["VietMed", "vietmed", "ViMed", "ViMed_Hard"]),
    Source("vietmed_ner", "VietMed-NER", "[18]", "hf", HF + "leduckhai/VietMed-NER",
           "leduckhai/VietMed-NER", ["data/test-*"], "test",
           "None (no explicit license)", "(none on HF)", "public", ["VietMed-NER"]),
    Source("vietmed_sum", "VietMed-Sum", "[19]", "hf", HF + "leduckhai/VietMed-Sum",
           "leduckhai/VietMed-Sum", ["data/test.test_*"], "test (Vietnamese configs)",
           "None (no explicit license)", "(none on HF)", "public", ["vietmed_sum"],
           "HF test parquets hold transcripts/summaries only (no audio). "
           "The audio of these questions is VietMed test recordings, so it verifies against "
           "the 'vietmed' source; VietMed-Sum supplies the summary labels.",
           audio_source="vietmed"),
    Source("vimd", "ViMD", "[21]", "hf", HF + "nguyendv02/ViMD_Dataset",
           "nguyendv02/ViMD_Dataset", ["data/test-*"], "test",
           "CC BY-NC-ND 4.0", "cc-by-nc-nd-4.0", "public", ["ViMD", "vimd"]),
    Source("vimedcss", "ViMedCSS", "[22]", "hf", HF + "tensorxt/ViMedCSS",
           "tensorxt/ViMedCSS", ["data/test-*", "data/hard-*", "ViMedCSS-Metadata/*"], "test + hard",
           "CC BY 4.0", "cc-by-4.0", "public", ["ViMedCSS", "vimedcss"]),
    Source("visec", "ViSEC", "[23]", "hf", HF + "Vinh727/HusTep_ViSEC",
           "Vinh727/HusTep_ViSEC", ["data/train-*"], "train (only split published)",
           "CC BY 4.0", "cc-by-4.0", "public", ["ViSEC", "visec"],
           "Official release is hf.co/datasets/hustep-lab/ViSEC (HuSTeP lab, HUST; CC BY 4.0; cites "
           "ICASSP 2024 DOI 10.1109/ICASSP48485.2024.10448373) which is currently unreachable. "
           "Vinh727/HusTep_ViSEC is a copy uploaded by a member of the hustep-lab HF org."),
    Source("vitosa", "ViToSA", "[24]", "hf", HF + "UIT-ViToSA/ViToSA-1.0",
           "UIT-ViToSA/ViToSA-1.0", ["data/test-*"], "test",
           "CC BY-NC-ND 4.0", "cc-by-nc-nd-4.0", "hf_gated", ["ViToSA", "vitosa"],
           "Accept terms on HF first."),
    Source("vlsp2020", "VLSP 2020", "[25]", "local", "https://vlsp.org.vn/vlsp2020/eval/asr",
           "", [], "test",
           "VLSP DUA", "not public (DUA)", "dua", ["VLSP 2020", "vlsp2020"],
           "Request the ASR test set from the VLSP organisers (vlsp.org.vn) under their data user agreement."),
    Source("vlsp2021_t1", "VLSP 2021 Task 1", "[26]", "local", "https://vlsp.org.vn/vlsp2021/eval/asr",
           "", [], "test",
           "VLSP DUA", "not public (DUA)", "dua", ["VLSP 2021 Task 1", "vlsp2021-task1"],
           "Request the ASR Task 1 test set from the VLSP organisers under their data user agreement."),
    Source("vlsp2021_t2", "VLSP 2021 Task 2", "[26]", "local", "https://vlsp.org.vn/vlsp2021/eval/asr",
           "", [], "test",
           "VLSP DUA", "not public (DUA)", "dua", ["VLSP 2021 Task 2", "vlsp2021-task2"],
           "Request the ASR Task 2 test set from the VLSP organisers under their data user agreement."),
    Source("vlsp2023", "VLSP 2023", "[27]", "local", "https://vlsp.org.vn/vlsp2023",
           "", [], "private_test",
           "VLSP UA", "not public (UA)", "dua", ["ASR-VLSP-2023", "vlsp2025"],
           "Request the VLSP 2023 ASR private test set from the VLSP organisers."),
    Source("vn_slu", "VN-SLU", "[28]", "gdrive",
           "https://drive.google.com/drive/folders/1BDKK8vg-tByTY2EUWi6aYDjqG1NIFG8H",
           "", [], "test", "None (no explicit license)", "(none; GitHub tuyen-tran1/VN-SLU)",
           "public", ["VN-SLU", "vn_slu"], "Downloaded with gdown; falls back to manual download.",
           git_repo="https://github.com/tuyen-tran1/VN-SLU"),
]


BY_KEY = {s.key: s for s in SOURCES}


def h20_of(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:20]


def drive_file_download(file_id: str, out: Path, timeout: int = 120) -> bool:
    """Download one public Google Drive file with a hard timeout."""
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    tmp = out.with_suffix(out.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as fh:
            ctype = r.headers.get("Content-Type", "")
            while chunk := r.read(1 << 16):
                fh.write(chunk)
        if "text/html" in ctype:          # quota / confirmation page instead of the file
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(out)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def write_wav_bytes(x, sr: int, subtype: str = "PCM_16") -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def mono_float(data) -> tuple[np.ndarray, int]:
    import soundfile as sf
    f = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    x, sr = sf.read(f, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def resample_interp(mono: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Resample mono audio via linear interpolation."""
    if sr == target_sr:
        return mono
    import numpy as np
    duration = len(mono) / float(sr)
    target_n = int(round(duration * target_sr))
    x_old = np.linspace(0, duration, len(mono), endpoint=False)
    x_new = np.linspace(0, duration, target_n, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def resample_poly(mono: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Resample mono audio via polyphase filtering."""
    if sr == target_sr:
        return mono
    import math
    import scipy.signal
    g = math.gcd(sr, target_sr)
    return scipy.signal.resample_poly(mono, target_sr // g, sr // g)


def canonical_separator(sr: int) -> np.ndarray:
    """300 ms silence + 500 ms 1 kHz beep (peak 0.2, 10 ms fades) + 300 ms silence."""
    import numpy as np
    n_pre, n_beep = int(round(sr * 0.3)), int(round(sr * 0.5))
    t = np.arange(n_beep) / float(sr)
    beep = (0.20 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    n_fade = int(round(sr * 0.010))
    if n_fade > 0 and 2 * n_fade <= n_beep:
        beep[:n_fade] *= np.linspace(0.0, 1.0, n_fade, endpoint=False, dtype=np.float32)
        beep[-n_fade:] *= np.linspace(1.0, 0.0, n_fade, endpoint=False, dtype=np.float32)
    z = np.zeros(n_pre, dtype=np.float32)
    return np.concatenate([z, beep, z])


def pilot_separator(sr: int) -> np.ndarray:
    """300 ms silence + 500 ms 1 kHz beep at -12 dBFS (no fade) + 300 ms silence."""
    import numpy as np
    n_pre, n_beep = int(round(sr * 0.3)), int(round(sr * 0.5))
    t = np.arange(n_beep) / float(sr)
    beep = (10.0 ** (-12.0 / 20.0) * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    z = np.zeros(n_pre, dtype=np.float32)
    return np.concatenate([z, beep, z])


def recipe_canonical(segs: list[bytes], sr: int, channels: int, subtype: str = "PCM_16") -> bytes:
    """Compose segments in mono with linear resampling and canonical beep separators."""
    import numpy as np
    sep = canonical_separator(sr)
    parts = []
    for i, b in enumerate(segs):
        m, s = mono_float(b)
        parts.append(resample_interp(m, s, sr))
        if i < len(segs) - 1:
            parts.append(sep)
    return write_wav_bytes(np.concatenate(parts), sr, subtype)


def recipe_sv_v2(segs: list[bytes], sr: int, channels: int, subtype: str = "PCM_16") -> bytes:
    """Compose speaker-verification segments at native rate/channels with canonical beep, then downmix to mono."""
    import numpy as np
    import soundfile as sf
    infos = [sf.info(io.BytesIO(b)) for b in segs]
    ch = infos[0].channels
    sep = canonical_separator(infos[0].samplerate)
    if ch > 1:
        sep = np.column_stack([sep] * ch)
    sigs = [sf.read(io.BytesIO(b), dtype="float32")[0] for b in segs]
    parts = []
    for i, x in enumerate(sigs):
        parts.append(x)
        if i < len(sigs) - 1:
            parts.append(sep)
    comp = np.clip(np.concatenate(parts, axis=0), -1.0, 1.0)
    sub = infos[0].subtype if infos[0].subtype in ("PCM_16", "PCM_24", "PCM_32") else "PCM_16"
    stage = write_wav_bytes(comp, infos[0].samplerate, sub)
    y, s = sf.read(io.BytesIO(stage), dtype="float32", always_2d=True)
    return write_wav_bytes(y.mean(axis=1), s, subtype)


def recipe_sv_pilot(segs: list[bytes], sr: int, channels: int, subtype: str = "PCM_16") -> bytes:
    """Compose segments in mono with polyphase resampling, -12 dBFS beep, and clipping."""
    import numpy as np
    sep = pilot_separator(sr)
    parts = []
    for i, b in enumerate(segs):
        m, s = mono_float(b)
        parts.append(resample_poly(m, s, sr))
        if i < len(segs) - 1:
            parts.append(sep)
    return write_wav_bytes(np.clip(np.concatenate(parts), -1.0, 1.0), sr, subtype)


RECIPES = {"canonical": recipe_canonical, "sv_v2": recipe_sv_v2, "sv_pilot": recipe_sv_pilot}
