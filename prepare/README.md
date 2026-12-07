# SAUVI Data Preparation

SAUVI does **not** redistribute any audio files. Instead, this directory provides
reproducible source mappings and scripts to:

1. Download only the required shards/files from the original upstream datasets.
2. Rebuild each audio clip (including composite clips) and verify its SHA-256 hash.
3. Map every question–answer item in a SAUVI manifest (`*.jsonl`) to its local audio
   file and output an eval-ready manifest (`*.eval.jsonl`) for `run_lalm.py`.

## Prerequisites

### 1. Python dependencies

```bash
pip install -r prepare/requirements.txt
```

Requires **Python >= 3.10**.

### 2. System tools (for music decoding)

`ffmpeg` and `ffprobe` must be available in `PATH` to decode MP3/AAC music clips
(`VietNamNhac` and `VietLyrics`).

### 3. Upstream dataset credentials

- **Hugging Face (gated datasets)**: Several speech corpora require accepting their
  dataset terms on Hugging Face (`speechcolab/gigaspeech2`,
  `FBK-MT/Speech-MASSIVE-test`, `UIT-ViToSA/ViToSA-1.0`). After accepting the terms,
  authenticate locally:
  ```bash
  hf auth login
  ```
- **Kaggle (VNTM music)**: Place your API token in `~/.kaggle/kaggle.json` or set
  `KAGGLE_USERNAME` + `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`).
- **VLSP (non-public DUA)**: 252 speech clips come from VLSP shared tasks under a
  Data User Agreement. See [VLSP.md](VLSP.md) for instructions on supplying your local
  copy via `--vlsp-root`.
- **VietLyrics (copyrighted songs)**: Only metadata and Zing MP3 links are public.
  Supply your locally obtained audio files via `--vietlyrics-root` (file names must
  contain the 8-character Zing ID, e.g. `ZW78OFU6`).

## Quick Start

Run from the repository root:

```bash
# Using the wrapper script (runs environment checks + logs output)
bash prepare/prepare.sh -m data/testmini.jsonl

# Or invoke the Python script directly
python prepare/prepare_audio.py \
  --manifest data/testmini.jsonl \
  --out-dir prepare/out
```

With user-supplied VLSP and VietLyrics folders:

```bash
bash prepare/prepare.sh \
  -m data/testmini.jsonl \
  --vlsp /path/to/vlsp \
  --vietlyrics /path/to/vietlyrics
```

The preparation script is **resumable**: already-downloaded upstream files under
`prepare/sources/` and already-verified audio clips under `prepare/out/audio/` are
reused on subsequent runs.

### Running Evaluation on the Prepared Manifest

Once preparation finishes, pass the generated `*.eval.jsonl` directly to `run_lalm.py`
(it contains absolute `audio_id` paths):

```bash
python run_lalm.py \
  --manifest prepare/out/testmini.eval.jsonl \
  --endpoint http://127.0.0.1:8901/v1/chat/completions \
  --model Qwen3-Omni-30B-A3B-Instruct \
  --threads 8
```

## Outputs (`--out-dir`, default `prepare/out/`)

| Path | Description |
|---|---|
| `audio/speech/` | Rebuilt and verified speech `.wav` clips |
| `audio/music/` | Rebuilt and verified music `.wav` clips |
| `<stem>.mapped.jsonl` | All selected questions annotated with `audio_path`, `audio_status`, `audio_sources`, and optional `audio_warning` |
| `<stem>.eval.jsonl` | **Eval-ready manifest**: only questions with usable audio, with `audio_id` rewritten to the absolute local path |
| `<stem>.missing.jsonl` | Questions whose audio could not be built, with the reason in `audio_status` (omitted if 0 missing) |
| `report.json` | Machine-readable per-clip and per-dataset summary |

### Audio Status Codes

| Status | Meaning |
|---|---|
| `ok` | Rebuilt clip matches the reference SHA-256 byte-for-byte |
| `ok_approx` | Decoded from a lossy upstream format (e.g. MultiMed-ST Ogg/Vorbis); differs only by decoder rounding (±1 LSB). Included in `*.eval.jsonl` by default; pass `--strict` to exclude |
| `not_built` | Upstream source unavailable (e.g. gated HF terms not accepted, missing Kaggle credentials, or non-public VLSP/VietLyrics) |
| `hash_mismatch` | Rebuilt clip did not match the reference hash (saved under `audio/*_nonexact/` for inspection) |
| `not_in_mapping` | `audio_id` was not found in the speech or music source mappings |

## Upstream Datasets

### Speech (`mappings/speech_audio_source_mapping.jsonl` — 7,995 clips)

| Source Key | Dataset | Host | Access |
|---|---|---|---|
| `gigaspeech2_vi` | GigaSpeech2-VI | Hugging Face (`speechcolab/gigaspeech2`) | Gated (`hf auth login`) |
| `multimed_st` | MultiMed-ST (also audio for VietMed / VietMed-Sum / Sentiment-Reasoning) | Hugging Face (`leduckhai/MultiMed-ST`) | Public |
| `speech_massive_vi` | Speech-MASSIVE (`vi-VN`) | Hugging Face (`FBK-MT/Speech-MASSIVE-test`) | Gated (`hf auth login`) |
| `vietmdd` | VietMDD | Google Drive (official authors' folder) | Public |
| `vietmed_ner` | VietMed-NER | Hugging Face (`leduckhai/VietMed-NER`) | Public |
| `vimd` | ViMD | Hugging Face (`nguyendv02/ViMD_Dataset`) | Public |
| `vimedcss` | ViMedCSS | Hugging Face (`tensorxt/ViMedCSS`) | Public |
| `visec` | ViSEC | Hugging Face (`Vinh727/HusTep_ViSEC`) | Public |
| `vitosa` | ViToSA | Hugging Face (`UIT-ViToSA/ViToSA-1.0`) | Gated (`hf auth login`) |
| `vn_slu` | VN-SLU | Google Drive (official authors' folder) | Public |
| `vlsp2020`, `vlsp2021_t1`, `vlsp2021_t2`, `vlsp2023` | VLSP 2020 / 2021 / 2023 | User-supplied (`--vlsp-root`) | DUA (see [VLSP.md](VLSP.md)) |

### Music (`mappings/music_audio_source_mapping.jsonl` — 3,153 clips)

| Source Key | Dataset | Host | Access |
|---|---|---|---|
| `vntm` | VNTM (Vietnam Traditional Music) | Kaggle (`homata123/vntm-for-building-model-5-genres`) | Kaggle API token |
| `vietnamnhac` | Vietnamese Institute for Musicology | Web (`vienamnhac.vn`) | Public |
| `vietlyrics` | VietLyrics (Zing MP3) | User-supplied (`--vietlyrics-root`) | User-supplied |

## Directory Layout

```text
prepare/
├── README.md                                 # This guide
├── VLSP.md                                   # Instructions for non-public VLSP audio
├── requirements.txt                          # Preparation-only Python dependencies
├── prepare_audio.py                          # Main CLI: download, rebuild, verify, map
├── prepare.sh                                # Bash wrapper with environment checks & logging
├── eval_ready.py                             # Standalone *.mapped.jsonl -> *.eval.jsonl converter
├── builders/
│   ├── __init__.py
│   ├── speech.py                             # Speech source registry, Drive downloader, beep recipes
│   └── music.py                              # Music source registry, Kaggle/web downloaders, builders
└── mappings/
    ├── speech_audio_source_mapping.jsonl     # Source mapping for speech clips
    └── music_audio_source_mapping.jsonl      # Source mapping for music clips
```

## CLI Reference (`prepare/prepare_audio.py`)

| Flag | Default | Description |
|---|---|---|
| `--manifest` | — | Input questions JSONL (required unless `--per-source` is set) |
| `--per-dataset` | `None` | With `--manifest`: process only the first `N` questions per dataset |
| `--per-source` | `None` | Without `--manifest`: sample `N` clips per source as a smoke test |
| `--mapping` | `prepare/mappings/speech_audio_source_mapping.jsonl` | Speech source mapping JSONL |
| `--music-mapping` | `prepare/mappings/music_audio_source_mapping.jsonl` | Music source mapping JSONL |
| `--data-root` | `prepare/sources` | Cache directory for downloaded upstream files |
| `--out-dir` | `prepare/out` | Output directory for rebuilt audio and manifests |
| `--vlsp-root` | `<data-root>/vlsp` | Directory containing user-supplied VLSP audio |
| `--vietlyrics-root` | `None` | Directory containing user-supplied VietLyrics audio |
| `--only` | `""` | Comma-separated source keys to process (e.g. `vimd,vntm`) |
| `--skip-download` | `False` | Only use files already cached in `--data-root` |
| `--strict` | `False` | Exclude `ok_approx` clips from `*.eval.jsonl` |
