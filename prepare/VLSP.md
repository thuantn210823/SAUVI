# VLSP Audio (Not Public)

252 speech clips in SAUVI come from VLSP shared tasks. The VLSP organisers
distribute this data only under a Data User Agreement (DUA), so
`prepare/prepare_audio.py` does **not** download it. Without it, preparation
still builds all other datasets and records these 252 clips as `not_built`.

| Source | Split used | Audio clips | Where to request it |
|---|---|---|---|
| VLSP 2020 (ASR) | `test` | 128 | https://vlsp.org.vn/vlsp2020/eval/asr |
| VLSP 2021 Task 1 (ASR) | `test` | 20 | https://vlsp.org.vn/vlsp2021/eval/asr |
| VLSP 2021 Task 2 (ASR) | `test` | 38 | https://vlsp.org.vn/vlsp2021/eval/asr |
| VLSP 2023 (ASR) | `private_test` | 66 | https://vlsp.org.vn/vlsp2023 |

## Steps

1. Request the datasets from the VLSP organisers and accept their data user agreement.
2. Place the audio files in one folder. Either:
   - copy or extract them anywhere under `prepare/sources/vlsp/`, or
   - keep them in their existing location and pass that directory with `--vlsp-root` (or `--vlsp` in `prepare/prepare.sh`).

   The folder layout and file names do not matter. SAUVI uses the VLSP WAV files
   byte-for-byte, so `prepare/prepare_audio.py` locates each needed clip by its
   content hash (SHA-256). Extra files in the folder (such as other splits) are
   ignored.

3. Re-run preparation:

   ```bash
   # If placed under prepare/sources/vlsp/
   python prepare/prepare_audio.py --manifest data/testmini.jsonl

   # If stored elsewhere
   python prepare/prepare_audio.py --manifest data/testmini.jsonl --vlsp-root /path/to/vlsp
   # or with the wrapper script:
   bash prepare/prepare.sh -m data/testmini.jsonl --vlsp /path/to/vlsp
   ```

The output logs how many clips were needed and found for each VLSP set. If some
clips remain missing, your local copy differs from the version used in the
benchmark (for example, re-encoded files or a different release).
