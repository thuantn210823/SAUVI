#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download upstream datasets needed for SAUVI and map every question to its local audio file.

Instead of downloading every full upstream corpus, this script works from a manifest
(or a per-source smoke-test sample):

  1. Select questions from a manifest (optionally the first N per dataset), or sample N
     audio items per source directly from the mappings.
  2. Determine which upstream files (Hugging Face parquet shards/archives, Google Drive
     files, Kaggle files, web files) contain the needed clips and download only those.
  3. Rebuild each clip using its source recipe and verify its SHA-256 hash.
  4. Write a mapped manifest (`*.mapped.jsonl`), an eval-ready manifest (`*.eval.jsonl`)
     with absolute `audio_id` paths for `run_lalm.py`, a missing-items file
     (`*.missing.jsonl`), and a summary `report.json`.

Examples:
  # Prepare all audio required by data/testmini.jsonl
  python prepare/prepare_audio.py --manifest data/testmini.jsonl --out-dir prepare/out

  # Prepare only the first 100 questions per dataset from a full manifest
  python prepare/prepare_audio.py --manifest data/sauvi.jsonl --per-dataset 100 --out-dir prepare/out

  # Smoke test without a manifest: sample 10 audio clips per source
  python prepare/prepare_audio.py --per-source 10 --out-dir prepare/out
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tarfile
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from builders.music import build_music, music_source_of_label  # noqa: E402
from builders.speech import AUDIO_EXT, BY_KEY, RECIPES, drive_file_download, h20_of, write_wav_bytes  # noqa: E402
from eval_ready import write_eval_ready  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Pinned Hugging Face dataset commits the source mapping was verified against
# (parquet row indices in "#row=N" depend on shard layout).
HF_REVISIONS: dict[str, str | None] = {
    "gigaspeech2_vi": "8dc0d0e502b7e6d5649a13cd4b677cf10c0b21e3",
    "speech_massive_vi": "2e6d34fb35e3ac7021980fb018e7894b151a5c8e",
    "vitosa": "ef2f17d449d4a88c61bf3c64ef4d46b32bf2354b",
    "vimd": "3a5b30157034e7eadd5c75fae1a820c6f9383398",
    "visec": "1bb363fe30c442815ca64df40cf9db4d408cdcd5",
    "multimed_st": "d8c3b300b0f2e2ec8fa2113df3bdbc25f5e64668",   # ok_approx (lossy ogg)
    "vimedcss": "b6959a18a08739464733930a872e7125c03e6558",
    "vietmed_ner": "e3d0393c733858402a7c04228f45d351d2ce6d8f",
}

# Questions of these datasets share the VietMed recordings (downloaded via MultiMed-ST)
AUDIO_SOURCE_ALIAS = {
    "vietmed": "multimed_st",
    "vietmed_sum": "multimed_st",
    "sentiment_reasoning": "multimed_st",
}
MUSIC_DATASETS = {"vietlyrics", "vntm", "vietnamnhac", "vietnam traditional music"}


# ----------------------------------------------------------------------------- utils
def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.replace("\\", "/"))


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def label_to_source(label: str) -> str | None:
    """Map manifest 'dataset' label to registry source key (case-insensitive)."""
    low = (label or "").strip().lower()
    for s in BY_KEY.values():
        if low == s.key or low in (x.lower() for x in s.manifest_labels):
            return s.key
    return None


def entry_items(e: dict) -> list[dict]:
    return [e["source"]] if e["kind"] == "single" else e["segments"]


def split_item(item: str) -> tuple[str, str, object]:
    """'f.parquet#row=3' -> (f.parquet, row, 3); 'a.tar.gz!x.wav' -> (a.tar.gz, member, x.wav);
    'drive/x.wav' -> (drive/x.wav, file, None); VLSP 'x.wav' is handled by kind=local."""
    if "#row=" in item:
        f, r = item.rsplit("#row=", 1)
        return f, "row", int(r)
    if "!" in item:
        f, m = item.split("!", 1)
        return f, "member", m
    return item, "file", None


def is_lossy(b: bytes) -> bool:
    """Ogg/Vorbis/Opus or MP3: decoding is not bit-exact across libvorbis/libmpg123 builds."""
    return b[:4] == b"OggS" or b[:3] == b"ID3" or (len(b) > 1 and b[0] == 0xFF and b[1] & 0xE0 == 0xE0)


def reencode(b: bytes, channels: int, subtype: str) -> bytes:
    """Decode audio bytes to float32 and write WAV with target channels and subtype."""
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    if x.shape[1] != channels:
        m = x.mean(axis=1, keepdims=True)
        x = m if channels == 1 else np.repeat(m, channels, axis=1)
    sub = subtype if subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT") else "PCM_16"
    return write_wav_bytes(x if x.shape[1] > 1 else x[:, 0], sr, sub)


# ------------------------------------------------------------------------- selection
def select_from_manifest(questions: list[dict], mapping: dict, per_dataset: int | None):
    by_ds = defaultdict(list)
    for q in questions:
        by_ds[q.get("dataset", "?")].append(q)
    chosen = []
    for ds, qs in by_ds.items():
        chosen.extend(qs[:per_dataset] if per_dataset else qs)
    names = {Path(q["audio_id"]).name for q in chosen}
    return chosen, sorted(n for n in names if n in mapping)


def select_from_mapping(mapping: dict, per_source: int):
    """Select N audio clips per source, preferring clips packed into the fewest source files."""
    by_src = defaultdict(list)
    for e in mapping.values():
        by_src[entry_items(e)[0]["source"]].append(e)
    names = []
    for src, entries in sorted(by_src.items()):
        file_count = Counter(split_item(g["item"])[0] for e in entries for g in entry_items(e))
        picked, files = [], set()
        for f, _ in file_count.most_common():
            files.add(f)
            for e in entries:
                if e in picked:
                    continue
                if all(split_item(g["item"])[0] in files for g in entry_items(e)
                       if g["source"] == src):
                    picked.append(e)
            if len(picked) >= per_source:
                break
        singles = [e for e in picked if e["kind"] == "single"]
        comps = [e for e in picked if e["kind"] == "composite"]
        n_comp = min(len(comps), max(per_source // 5, 1)) if comps else 0
        sel = comps[:n_comp] + singles[:per_source - n_comp]
        names += [e["audio"] for e in sel]
    return sorted(names)


# -------------------------------------------------------------------------- download
def hf_download(src: str, files: list[str], data_root: Path, log) -> dict[str, str]:
    from huggingface_hub import HfApi, hf_hub_download
    s = BY_KEY[src]
    rev = HF_REVISIONS.get(src) or s.revision or None
    status = {}
    try:
        sha = HfApi().dataset_info(s.repo_id, revision=rev).sha
        log(f"  [{src}] {s.repo_id}@{sha[:10]} ({'pinned' if rev else 'main, not pinned'})")
    except Exception as exc:  # noqa: BLE001
        log(f"  [{src}] cannot read repo info: {type(exc).__name__}: {str(exc)[:200]}")
    for f in files:
        try:
            hf_hub_download(s.repo_id, f, repo_type="dataset", revision=rev,
                            local_dir=str(data_root / src))
            status[f] = "OK"
        except Exception as exc:  # noqa: BLE001  gated / auth / network
            msg = f"{type(exc).__name__}: {str(exc)[:300]}"
            if any(k in msg for k in ("401", "403", "Gated", "gated")):
                msg = f"ACCESS REQUIRED: accept the terms at {s.url} and run `hf auth login` ({msg[:120]})"
            status[f] = msg
            log(f"  [{src}] {f}: {msg}")
    return status


def drive_listing(src: str, data_root: Path, log) -> dict[str, str]:
    """Map path (NFC, relative to the Drive folder) -> file id, cached on disk."""
    cache = data_root / src / "drive_listing.json"
    if cache.exists():
        return json.loads(cache.read_text("utf-8"))
    import gdown
    log(f"  [{src}] listing Google Drive folder (this may take a few minutes) ...")
    files = gdown.download_folder(BY_KEY[src].url, skip_download=True, quiet=True)
    if files is None:
        raise RuntimeError("gdown could not list the folder")
    listing = {nfc(f.path): f.id for f in files}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(listing, ensure_ascii=False, indent=0), "utf-8")
    return listing


def gdrive_download(src: str, files: list[str], data_root: Path, log) -> dict[str, str]:
    status = {}
    try:
        listing = drive_listing(src, data_root, log)
    except Exception as exc:  # noqa: BLE001
        return {f: f"DRIVE LISTING FAILED: {type(exc).__name__}: {exc}" for f in files}
    for f in files:
        rel = nfc(f[len("drive/"):]) if f.startswith("drive/") else nfc(f)
        out = data_root / src / "drive" / rel
        if out.exists() and out.stat().st_size > 0:
            status[f] = "OK"
            continue
        fid = listing.get(rel)
        if fid is None:
            status[f] = "NOT IN DRIVE LISTING"
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            if drive_file_download(fid, out, timeout=600):
                status[f] = "OK"
                break
            time.sleep(5 * (attempt + 1))
        else:
            status[f] = "DOWNLOAD FAILED (Drive quota/rate limit? re-run to resume)"
    bad = sum(v != "OK" for v in status.values())
    log(f"  [{src}] Drive: {len(files) - bad}/{len(files)} files OK")
    return status


# ----------------------------------------------------------------------------- read
def audio_columns(pf) -> list[str]:
    sch = pf.schema_arrow
    return [n for n in sch.names
            if str(sch.field(n).type).startswith("struct") and "bytes" in str(sch.field(n).type)]


def read_parquet_rows(path: Path, rows: set[int]):
    """Read only the row groups holding the requested row indices; yield (row, audio bytes list)
    one row group at a time, so memory stays bounded by a single row group."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = audio_columns(pf)
    if not cols:
        return
    start = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        hit = [r for r in rows if start <= r < start + n]
        if hit:
            t = pf.read_row_group(rg, columns=cols).to_pydict()
            for r in hit:
                cells = [(t[c][r - start] or {}).get("bytes") for c in cols]
                yield r, [b for b in cells if b]
            del t
        start += n


def read_archive_members(path: Path, members: set[str]):
    """Yield (member, bytes) one member at a time."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for m in members & set(z.namelist()):
                yield m, z.read(m)
        return
    left = set(members)
    with tarfile.open(path, "r:*") as t:       # streamed: stop once everything is found
        for m in t:
            if m.isfile() and m.name in left:
                yield m.name, t.extractfile(m).read()
                left.discard(m.name)
                if not left:
                    break


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, help="questions JSONL (fields audio_id, dataset, ...)")
    ap.add_argument("--per-dataset", type=int, default=None,
                    help="with --manifest: keep only the first N questions of each dataset")
    ap.add_argument("--per-source", type=int, default=None,
                    help="without --manifest: sample N audio clips per source from the mappings")
    ap.add_argument("--mapping", type=Path, default=HERE / "mappings" / "speech_audio_source_mapping.jsonl",
                    help="speech source mapping JSONL")
    ap.add_argument("--music-mapping", type=Path, default=HERE / "mappings" / "music_audio_source_mapping.jsonl",
                    help="music source mapping JSONL")
    ap.add_argument("--data-root", type=Path, default=HERE / "sources",
                    help="directory to cache downloaded upstream source files")
    ap.add_argument("--vlsp-root", type=Path, default=None,
                    help="directory containing user-supplied VLSP audio (default: <data-root>/vlsp)")
    ap.add_argument("--vietlyrics-root", type=Path, default=None,
                    help="directory containing user-supplied VietLyrics songs (file names must contain the Zing ID)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "out",
                    help="output directory for rebuilt audio and eval-ready manifests")
    ap.add_argument("--only", default="", help="comma-separated source keys to process")
    ap.add_argument("--skip-download", action="store_true", help="only use files already present in --data-root")
    ap.add_argument("--strict", action="store_true",
                    help="reject audio decoded from lossy sources (e.g. MultiMed-ST ogg) that differ "
                         "by decoder rounding; by default they are kept as ok_approx")
    a = ap.parse_args()
    if not a.manifest and not a.per_source:
        ap.error("provide --manifest, or --per-source N for a smoke test without questions")
    a.vlsp_root = a.vlsp_root or a.data_root / "vlsp"
    only = {k.strip() for k in a.only.split(",") if k.strip()}
    log = lambda m: print(m, flush=True)  # noqa: E731

    mapping = {e["audio"]: e for e in read_jsonl(a.mapping)}
    music_map = ({e["audio"]: e for e in read_jsonl(a.music_mapping)}
                 if a.music_mapping.exists() else {})
    if a.manifest:
        questions, names = select_from_manifest(read_jsonl(a.manifest), mapping, a.per_dataset)
        music_names = sorted({Path(q["audio_id"]).name for q in questions} & set(music_map))
    else:
        questions, names = None, select_from_mapping(mapping, a.per_source)
        by_src = defaultdict(list)
        for n, e in sorted(music_map.items()):
            by_src[e["source"]].append(n)
        music_names = [n for v in by_src.values() for n in v[:a.per_source]]
    if only:
        names = [n for n in names if all(g["source"] in only for g in entry_items(mapping[n]))]
        music_names = [n for n in music_names if music_map[n]["source"] in only]
    log(f"speech audio to build: {len(names)}, music: {len(music_names)}"
        + (f" (for {len(questions)} selected questions)" if questions is not None else ""))

    speech = a.out_dir / "audio" / "speech"
    nonexact = a.out_dir / "audio" / "speech_nonexact"
    speech.mkdir(parents=True, exist_ok=True)
    nonexact.mkdir(parents=True, exist_ok=True)

    result: dict[str, str] = {}               # audio name -> status
    approx_file = a.out_dir / "approx.txt"    # audio kept as ok_approx by earlier runs
    prev_approx = set(approx_file.read_text("utf-8").split()) if approx_file.exists() else set()
    todo = []
    for n in names:                           # reuse audio already built and verified
        p = speech / n
        if p.exists() and h20_of(p.read_bytes()) == n[6:26]:
            result[n] = "ok"
        elif p.exists() and not a.strict and n in prev_approx:
            result[n] = "ok_approx: decoded from lossy source (built in a previous run)"
        else:
            todo.append(n)
    if len(todo) < len(names):
        log(f"already built and verified: {len(names) - len(todo)}")

    # plan: source -> file -> locator -> [(audio, segment index | None)]
    plan = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for n in todo:
        e = mapping[n]
        for i, g in enumerate(entry_items(e)):
            f, kind, loc = split_item(g["item"])
            if BY_KEY[g["source"]].kind == "local":
                f, kind, loc = "<vlsp>", "hash", n[6:26]
            plan[g["source"]][f][(kind, loc)].append((n, None if e["kind"] == "single" else i))

    # 1) download only the files the plan needs
    dl_status: dict[tuple[str, str], str] = {}
    if not a.skip_download:
        for src, files in sorted(plan.items()):
            s = BY_KEY[src]
            fl = sorted(files)
            if s.kind in ("hf", "hf_tar"):
                st = hf_download(src, fl, a.data_root, log)
            elif s.kind == "gdrive":
                st = gdrive_download(src, fl, a.data_root, log)
            else:
                st = {f: "LOCAL" for f in fl}
            dl_status.update({(src, f): v for f, v in st.items()})

    # 2) read the needed bytes
    # Single audio are written as soon as they are built and composite segments are kept
    # in a temporary folder on disk, so memory does not grow with the number of audio.
    lossy: set[str] = set()                   # audio built from a lossy (ogg/mp3) source item
    seg_dir = a.out_dir / "_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_files: dict[tuple[str, int], Path] = {}
    found_src, need_src = Counter(), Counter()

    def emit(n: str, data: bytes):
        ok = h20_of(data) == n[6:26]
        approx = not ok and n in lossy and not a.strict
        (speech if ok or approx else nonexact).joinpath(n).write_bytes(data)
        result[n] = "ok" if ok else ("ok_approx: decoded from lossy source, differs from the "
                                     "reference hash only by decoder rounding" if approx else "hash_mismatch")

    def deliver(uses, blobs: list[bytes]):
        for n, idx in uses:
            if blobs and is_lossy(blobs[0]):
                lossy.add(n)
            if idx is None:
                e = mapping[n]
                b0 = None
                for b in blobs:               # several audio columns: take the one that verifies
                    out = b if e["build"].get("copy") else reencode(
                        b, e["build"]["reencode"]["channels"], e["build"]["reencode"]["subtype"])
                    b0 = b0 or out
                    if h20_of(out) == n[6:26]:
                        b0 = out
                        break
                emit(n, b0)
            else:
                sp = seg_dir / f"{n[6:26]}_{idx}.bin"
                sp.write_bytes(blobs[0])
                seg_files[(n, idx)] = sp

    try:
        for src, files in sorted(plan.items()):
            for f, locs in files.items():
                need_src[src] += len(locs)
                if f == "<vlsp>":
                    want = {loc: uses for (_, loc), uses in locs.items()}
                    if a.vlsp_root.is_dir():
                        for p in a.vlsp_root.rglob("*"):
                            if want and p.is_file() and p.suffix.lower() in AUDIO_EXT:
                                b = p.read_bytes()
                                uses = want.pop(h20_of(b), None)
                                if uses:
                                    deliver(uses, [b])
                                    found_src[src] += 1
                    continue
                path = a.data_root / src / (("drive/" + nfc(f[6:])) if f.startswith("drive/") else f)
                if not path.exists():
                    continue
                try:
                    kinds = {k for k, _ in locs}
                    if kinds == {"row"}:
                        for r, blobs in read_parquet_rows(path, {loc for _, loc in locs}):
                            if blobs:
                                deliver(locs[("row", r)], blobs)
                                found_src[src] += 1
                    elif kinds == {"member"}:
                        for m, b in read_archive_members(path, {loc for _, loc in locs}):
                            deliver(locs[("member", m)], [b])
                            found_src[src] += 1
                    else:                         # plain file (e.g. VietMDD wav)
                        for (_, _), uses in locs.items():
                            deliver(uses, [path.read_bytes()])
                            found_src[src] += 1
                except Exception as exc:  # noqa: BLE001  corrupt / partial download
                    log(f"  [{src}] cannot read {path}: {type(exc).__name__}: {exc}")

        # 3) build + verify the composite audio (single audio were written in step 2)
        for n in todo:
            e = mapping[n]
            if e["kind"] == "composite":
                paths = [seg_files.get((n, i)) for i in range(len(e["segments"]))]
                if all(p is not None for p in paths):
                    emit(n, RECIPES[e["build"]["recipe"]]([p.read_bytes() for p in paths], e["sample_rate"],
                                                          e["channels"], e["build"]["subtype"]))
    finally:
        shutil.rmtree(seg_dir, ignore_errors=True)

    def why_missing(n: str) -> str:
        for g in entry_items(mapping[n]):
            s = BY_KEY[g["source"]]
            if s.kind == "local":
                return f"not_built: {g['source']} is VLSP (not public, see prepare/VLSP.md)"
            f = split_item(g["item"])[0]
            st = dl_status.get((g["source"], f))
            if st and st != "OK":
                return f"not_built: {g['source']} {f}: {st}"
        return "not_built: source item not found in the downloaded file(s)"

    for n in names:
        result.setdefault(n, why_missing(n))

    # 4) report per speech source
    if need_src:
        log("\nspeech per source (source items found / needed):")
        for src in sorted(need_src):
            log(f"  {src:20s} {found_src[src]:5d} / {need_src[src]:5d}")
    st = Counter(v.split(":")[0] for v in result.values())
    log(f"speech audio: ok={st['ok']} ok_approx={st['ok_approx']} hash_mismatch={st['hash_mismatch']} "
        f"not_built={st['not_built']}")
    approx_names = prev_approx | {n for n, v in result.items() if v.startswith("ok_approx")}
    approx_names -= {n for n, v in result.items() if v == "ok"}
    approx_file.write_text("".join(n + "\n" for n in sorted(approx_names)), "utf-8")

    # 4b) music (rebuilt strictly from original upstream sources)
    music_dir = a.out_dir / "audio" / "music"
    mresult: dict[str, str] = {}
    if music_names:
        log(f"\nmusic audio to build: {len(music_names)}")
        mresult = build_music(music_names, music_map, a.data_root, music_dir, a.vietlyrics_root,
                              a.skip_download, a.strict, log)
        msrc = defaultdict(Counter)
        for n, v in mresult.items():
            msrc[music_map.get(n, {}).get("source", "unknown")][v.split(":")[0]] += 1
        for src, c in sorted(msrc.items()):
            log(f"  {src:20s} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
        for n, v in sorted(mresult.items()):
            if v.startswith("not_built") and music_map.get(n, {}).get("source") != "vietlyrics":
                log(f"  {n}: {v}")

    report = {"audio": result, "music": mresult}

    # 5) map the questions to their audio
    if questions is not None:
        out_q, per_ds = [], defaultdict(Counter)
        for q in questions:
            name = Path(q["audio_id"]).name
            src_label = label_to_source(q.get("dataset", ""))
            q2 = dict(q)
            if name in mapping:
                e = mapping[name]
                srcs = sorted({g["source"] for g in entry_items(e)})
                status = result.get(name, "not_selected")
                q2["audio_path"] = (str((speech / name).resolve())
                                    if status.split(":")[0] in ("ok", "ok_approx") else None)
                q2["audio_sources"] = [f"{g['source']}:{g['item']}" for g in entry_items(e)]
                expect = AUDIO_SOURCE_ALIAS.get(src_label, src_label)
                if expect and expect not in srcs:
                    q2["audio_warning"] = f"dataset '{q.get('dataset')}' but audio comes from {srcs}"
            elif name in music_map:
                e = music_map[name]
                status = mresult.get(name, "not_selected")
                q2["audio_path"] = (str((music_dir / name).resolve())
                                    if status.split(":")[0] in ("ok", "ok_approx") else None)
                q2["audio_sources"] = [f"{e['source']}:{e['item']}"] + ([e["link"]] if e.get("link") else [])
                ms = music_source_of_label(q.get("dataset", ""))
                if ms and ms != e["source"]:
                    q2["audio_warning"] = f"dataset '{q.get('dataset')}' but audio comes from {e['source']}"
            elif q.get("dataset", "").lower() in MUSIC_DATASETS or "/music/" in q["audio_id"]:
                status, q2["audio_path"] = "not_in_mapping: music audio missing from the music mapping", None
            else:
                status, q2["audio_path"] = "not_in_mapping", None
            q2["audio_status"] = status
            out_q.append(q2)
            per_ds[q.get("dataset", "?")][status.split(":")[0]] += 1
            if "audio_warning" in q2:
                per_ds[q.get("dataset", "?")]["label_mismatch"] += 1
        out_path = a.out_dir / (a.manifest.stem + ".mapped.jsonl")
        with open(out_path, "w", encoding="utf-8") as fh:
            for q in out_q:
                fh.write(json.dumps(q, ensure_ascii=False) + "\n")
        log("\nquestions per dataset:")
        for ds in sorted(per_ds):
            log(f"  {ds:28s} " + "  ".join(f"{k}={v}" for k, v in sorted(per_ds[ds].items())))
        tot = Counter(q["audio_status"].split(":")[0] for q in out_q)
        log(f"questions: {len(out_q)}  " + "  ".join(f"{k}={v}" for k, v in sorted(tot.items())))
        log(f"mapped manifest: {out_path}")
        ev, n_ok, n_bad = write_eval_ready(out_path, allow_approx=not a.strict)
        log(f"eval-ready manifest: {ev} ({n_ok} questions"
            + (f", {n_bad} without audio -> {a.manifest.stem}.missing.jsonl)" if n_bad else ")"))
        report["questions"] = {ds: dict(c) for ds, c in per_ds.items()}

    (a.out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    log(f"report: {a.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
