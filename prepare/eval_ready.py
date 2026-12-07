#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a *.mapped.jsonl file into an eval-ready manifest for run_lalm.py.

`run_lalm.py` reads `item["audio_id"]` and resolves it against the current working
directory. This script replaces `audio_id` with the absolute path of the rebuilt audio
file and keeps only questions with usable audio (the remaining items are written to
`<stem>.missing.jsonl`).

Examples:
  python prepare/eval_ready.py prepare/out/testmini.mapped.jsonl
  python prepare/eval_ready.py prepare/out/testmini.mapped.jsonl --allow-approx
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

HELPER = ("audio_path", "audio_status", "audio_check", "audio_sources", "audio_warning")


def write_eval_ready(mapped: Path, allow_approx: bool = False) -> tuple[Path, int, int]:
    good = {"ok", "ok_approx"} if allow_approx else {"ok"}
    stem = mapped.name[: -len(".mapped.jsonl")] if mapped.name.endswith(".mapped.jsonl") else mapped.stem
    out_ok, out_bad = mapped.with_name(stem + ".eval.jsonl"), mapped.with_name(stem + ".missing.jsonl")
    n_ok = n_bad = 0
    with open(mapped, encoding="utf-8") as fh, open(out_ok, "w", encoding="utf-8") as fo, \
            open(out_bad, "w", encoding="utf-8") as fb:
        for line in fh:
            if not line.strip():
                continue
            q = json.loads(line)
            st = (q.get("audio_status") or "").split(":")[0]
            p = q.get("audio_path")
            if st in good and p and os.path.isfile(p):
                item = {k: v for k, v in q.items() if k not in HELPER}
                item["audio_id"] = str(Path(p).resolve())
                fo.write(json.dumps(item, ensure_ascii=False) + "\n")
                n_ok += 1
            else:
                fb.write(json.dumps(q, ensure_ascii=False) + "\n")
                n_bad += 1
    if not n_bad:
        out_bad.unlink()
    return out_ok, n_ok, n_bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mapped", type=Path, help="path to <stem>.mapped.jsonl")
    ap.add_argument("--allow-approx", action="store_true",
                    help="keep ok_approx audio (lossy sources such as MultiMed-ST with decoder rounding)")
    a = ap.parse_args()
    out, n_ok, n_bad = write_eval_ready(a.mapped, a.allow_approx)
    print(f"eval-ready: {out} ({n_ok} questions)" + (f"; without usable audio: {n_bad}" if n_bad else ""))
