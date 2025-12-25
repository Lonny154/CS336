from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

from cs336_basics.submit import run_train_bpe  # adjust import if your module path differs


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def main() -> None:
    print(">>> ENTERED main() <<<", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to TinyStories .txt file")
    ap.add_argument("--outdir", default="artifacts/bpe_tinystories_10k", help="Output directory")
    ap.add_argument("--vocab_size", type=int, default=10_000)
    ap.add_argument("--eot", default="<|endoftext|>")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    special_tokens = [args.eot]

    t0 = time.perf_counter()
    vocab, merges = run_train_bpe(
        input_path=args.input,
        vocab_size=args.vocab_size,
        special_tokens=special_tokens,
    )
    t1 = time.perf_counter()

    # ---- Serialize (two formats) ----
    # A) JSON with base64 so bytes survive cleanly
    vocab_json = {
        "vocab_size": len(vocab),
        "special_tokens": special_tokens,
        "id_to_token_b64": {str(i): b64(tok) for i, tok in vocab.items()},
    }
    merges_json = {
        "num_merges": len(merges),
        "merges_b64": [(b64(a), b64(b)) for (a, b) in merges],
    }
    (outdir / "vocab_b64.json").write_text(json.dumps(vocab_json, indent=2), encoding="utf-8")
    (outdir / "merges_b64.json").write_text(json.dumps(merges_json, indent=2), encoding="utf-8")

    # B) “Human-ish” inspection files (best-effort readable)
    # Note: tokens may be non-utf8 bytes; decode with replacement so the file is viewable.
    def safe_decode(x: bytes) -> str:
        return x.decode("utf-8", errors="replace")

    (outdir / "vocab_readable.txt").write_text(
        "\n".join(f"{i}\t{safe_decode(tok)}\tlen_bytes={len(tok)}" for i, tok in vocab.items()),
        encoding="utf-8",
    )
    (outdir / "merges_readable.txt").write_text(
        "\n".join(f"{safe_decode(a)} {safe_decode(b)}" for (a, b) in merges),
        encoding="utf-8",
    )

    # ---- Checks and reporting ----
    # confirm special token exists in vocab bytes
    eot_bytes = args.eot.encode("utf-8")
    has_eot = any(tok == eot_bytes for tok in vocab.values())

    # longest token by byte length
    longest_id, longest_bytes = max(vocab.items(), key=lambda kv: len(kv[1]))
    longest_len = len(longest_bytes)
    longest_preview = safe_decode(longest_bytes)

    print("=== Training complete ===")
    print(f"Input: {args.input}")
    print(f"Target vocab_size: {args.vocab_size}")
    print(f"Actual vocab_size: {len(vocab)}")
    print(f"Merges learned: {len(merges)}")
    print(f"Has <|endoftext|> in vocab: {has_eot}")
    print(f"Training wall time (seconds): {t1 - t0:.2f}")

    print("\n=== Longest token ===")
    print(f"Token id: {longest_id}")
    print(f"Byte length: {longest_len}")
    print(f"UTF-8 preview (lossy): {repr(longest_preview)}")

    print("\nSaved to:", outdir.resolve())


if __name__ == "__main__":
    main()
