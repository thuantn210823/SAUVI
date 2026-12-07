#!/usr/bin/env bash
# SAUVI: download upstream audio sources and map questions -> local audio files.
#
# Usage:
#   bash prepare/prepare.sh -m data/testmini.jsonl
#   bash prepare/prepare.sh -m data/testmini.jsonl -n 10
#   bash prepare/prepare.sh -n 5                                        # smoke test without manifest
#   bash prepare/prepare.sh -m data/sauvi.jsonl --vlsp /data/vlsp --vietlyrics /data/zing --strict
#
# Options:
#   -m, --manifest FILE      questions JSONL manifest (each line must have audio_id)
#   -n, --per-dataset N      with -m: first N questions per dataset; without -m: N clips per source
#   -o, --out-dir DIR        output directory (default: prepare/out)
#   -d, --data-root DIR      cache directory for downloaded upstream files (default: prepare/sources)
#       --only KEYS          comma-separated source keys to process
#       --vlsp DIR           directory containing user-supplied VLSP audio (see prepare/VLSP.md)
#       --vietlyrics DIR     directory containing user-supplied VietLyrics audio files
#       --strict             exclude ok_approx audio (lossy sources with decoder rounding)
#       --skip-download      only use files already cached in --data-root
#       --skip-check         skip environment and dependency checks
#   -h, --help               show this help message
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

MANIFEST=""; PER=""; OUT="$HERE/out"; DATA_ROOT="$HERE/sources"
ONLY=""; VLSP=""; VIETLYRICS=""; STRICT=""; SKIP_DL=""; SKIP_CHECK=""

usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
die()   { echo "ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--manifest)     MANIFEST="$2"; shift 2 ;;
    -n|--per-dataset)  PER="$2"; shift 2 ;;
    -o|--out-dir)      OUT="$2"; shift 2 ;;
    -d|--data-root)    DATA_ROOT="$2"; shift 2 ;;
    --only)            ONLY="$2"; shift 2 ;;
    --vlsp)            VLSP="$2"; shift 2 ;;
    --vietlyrics)      VIETLYRICS="$2"; shift 2 ;;
    --strict)          STRICT="--strict"; shift ;;
    --skip-download)   SKIP_DL="--skip-download"; shift ;;
    --skip-check)      SKIP_CHECK=1; shift ;;
    -h|--help)         usage 0 ;;
    *)                 echo "unknown option: $1" >&2; usage 1 ;;
  esac
done

[[ -n "$MANIFEST" || -n "$PER" ]] || { echo "provide -m FILE or -n N" >&2; usage 1; }
[[ -z "$MANIFEST" || -f "$MANIFEST" ]] || die "manifest not found: $MANIFEST"
[[ -z "$PER" || "$PER" =~ ^[0-9]+$ ]] || die "-n must be a non-negative integer"
[[ -z "$VLSP" || -d "$VLSP" ]] || die "VLSP directory not found: $VLSP"
[[ -z "$VIETLYRICS" || -d "$VIETLYRICS" ]] || die "VietLyrics directory not found: $VIETLYRICS"

# ---------------------------------------------------------------- environment checks
if [[ -z "$SKIP_CHECK" ]]; then
  command -v "$PY" >/dev/null || die "Python executable not found: $PY"
  "$PY" - <<'EOF' || die "missing Python packages: pip install -r prepare/requirements.txt"
import sys
assert sys.version_info >= (3, 10), "Python >= 3.10 is required"
missing = []
for m in ("numpy", "soundfile", "pyarrow", "scipy", "huggingface_hub", "gdown"):
    try:
        __import__(m)
    except ImportError:
        missing.append(m)
if missing:
    print("missing:", " ".join(missing))
    sys.exit(1)
EOF
  for b in ffmpeg ffprobe; do
    command -v "$b" >/dev/null || echo "WARN: $b not found in PATH (required for VietNamNhac/VietLyrics music)" >&2
  done
  if ! "$PY" -c "from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)" 2>/dev/null; then
    echo "WARN: not logged in to Hugging Face (run 'hf auth login') — gated datasets will fail to download" >&2
  fi
fi

mkdir -p "$OUT"
LOG="$OUT/run_$(date +%Y%m%d_%H%M%S).log"
echo "log: $LOG"

# ------------------------------------------------------------------------------- run
CMD=("$PY" "$HERE/prepare_audio.py" --out-dir "$OUT" --data-root "$DATA_ROOT")
if [[ -n "$MANIFEST" ]]; then
  CMD+=(--manifest "$MANIFEST")
  [[ -n "$PER" ]] && CMD+=(--per-dataset "$PER")
else
  CMD+=(--per-source "$PER")
fi
[[ -n "$ONLY" ]]       && CMD+=(--only "$ONLY")
[[ -n "$VLSP" ]]       && CMD+=(--vlsp-root "$VLSP")
[[ -n "$VIETLYRICS" ]] && CMD+=(--vietlyrics-root "$VIETLYRICS")
[[ -n "$STRICT" ]]     && CMD+=("$STRICT")
[[ -n "$SKIP_DL" ]]    && CMD+=("$SKIP_DL")

echo "+ ${CMD[*]}" | tee "$LOG"
set +e
PYTHONWARNINGS=ignore "${CMD[@]}" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e
[[ $RC -eq 0 ]] || die "preparation failed (exit $RC), see $LOG"

# --------------------------------------------------------------------------- summary
if [[ -n "$MANIFEST" ]]; then
  STEM="$(basename "$MANIFEST")"
  STEM="${STEM%.jsonl}"
  EVAL="$OUT/$STEM.eval.jsonl"
  MISS="$OUT/$STEM.missing.jsonl"
  echo
  echo "==> eval-ready : $EVAL ($(wc -l < "$EVAL") questions)"
  [[ -f "$MISS" ]] && echo "==> missing    : $MISS ($(wc -l < "$MISS") questions)"
  echo "==> run eval   : python run_lalm.py --manifest $EVAL --endpoint <URL> --model <MODEL>"
else
  echo
  echo "==> report: $OUT/report.json"
fi
