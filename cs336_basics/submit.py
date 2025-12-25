from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable
from typing import Any

import regex as re

_GPT2_PAT_STR = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^ \t\n\r\f\v\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_GPT2_TOKEN_PATTERN = re.compile(_GPT2_PAT_STR)


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """
    Build a GPT-2 compatible BPE tokenizer from the provided vocab and merges.
    """
    import tiktoken

    special_tokens = special_tokens or []
    special_token_bytes = {token.encode("utf-8") for token in special_tokens}
    byte_to_id = {token_bytes: idx for idx, token_bytes in vocab.items()}

    specials_map: dict[str, int] = {}
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes in byte_to_id:
            specials_map[token] = byte_to_id[token_bytes]

    mergeable_ranks = {token_bytes: idx for token_bytes, idx in byte_to_id.items() if token_bytes not in special_token_bytes}

    encoding = tiktoken.Encoding(
        name="custom-bpe",
        pat_str=_GPT2_PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=specials_map,
    )

    special_tokens_sorted = sorted(specials_map.items(), key=lambda kv: len(kv[0]), reverse=True)

    class _Tokenizer:
        def __init__(self, encoding: tiktoken.Encoding):
            self._encoding = encoding

        def _encode_with_specials(self, text: str) -> list[int]:
            """Greedily match longest special tokens, then BPE-encode the rest."""
            out: list[int] = []
            i = 0
            buffer: list[str] = []
            while i < len(text):
                matched = False
                for token_str, token_id in special_tokens_sorted:
                    if text.startswith(token_str, i):
                        if buffer:
                            out.extend(self._encoding.encode_ordinary("".join(buffer)))
                            buffer.clear()
                        out.append(token_id)
                        i += len(token_str)
                        matched = True
                        break
                if not matched:
                    buffer.append(text[i])
                    i += 1
            if buffer:
                out.extend(self._encoding.encode_ordinary("".join(buffer)))
            return out

        def encode(self, text: str) -> list[int]:
            return self._encode_with_specials(text)

        def decode(self, ids: list[int]) -> str:
            return self._encoding.decode(ids)

        def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
            for chunk in iterable:
                for _id in self._encode_with_specials(chunk):
                    yield _id

    return _Tokenizer(encoding)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a simple BPE tokenizer on the corpus at `input_path`.
    """

    def merge_word(word: tuple[tuple[int, ...], ...], pair: tuple[tuple[int, ...], tuple[int, ...]], new_sym: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        merged: list[tuple[int, ...]] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                merged.append(new_sym)
                i += 2
            else:
                merged.append(word[i])
                i += 1
        return tuple(merged)

    def symbol_to_bytes(symbol: tuple[int, ...]) -> bytes:
        return bytes(symbol)

    special_tokens = special_tokens or []
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Remove special tokens from training corpus so they are kept intact.
    for token in special_tokens:
        text = text.replace(token, "")

    vocab_counter: Counter[tuple[tuple[int, ...], ...]] = Counter()
    for token in _GPT2_TOKEN_PATTERN.findall(text):
        token_bytes = token.encode("utf-8")
        if not token_bytes:
            continue
        symbols = tuple((b,) for b in token_bytes)
        vocab_counter[symbols] += 1

    vocab_list: list[bytes] = []
    seen_tokens: set[bytes] = set()
    for i in range(256):
        b = bytes([i])
        vocab_list.append(b)
        seen_tokens.add(b)
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes not in seen_tokens:
            vocab_list.append(token_bytes)
            seen_tokens.add(token_bytes)

    merges: list[tuple[bytes, bytes]] = []
    while len(vocab_list) < vocab_size:
        pair_counts: Counter[tuple[tuple[int, ...], tuple[int, ...]]] = Counter()
        for word, freq in vocab_counter.items():
            if len(word) < 2:
                continue
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i + 1])] += freq

        if not pair_counts:
            break

        best_pair = max(pair_counts.items(), key=lambda item: (item[1], item[0]))[0]
        new_symbol = best_pair[0] + best_pair[1]
        merges.append((symbol_to_bytes(best_pair[0]), symbol_to_bytes(best_pair[1])))
        vocab_list.append(symbol_to_bytes(new_symbol))

        new_counter: Counter[tuple[tuple[int, ...], ...]] = Counter()
        for word, freq in vocab_counter.items():
            merged_word = merge_word(word, best_pair, new_symbol)
            new_counter[merged_word] += freq
        vocab_counter = new_counter

    vocab = {idx: token for idx, token in enumerate(vocab_list)}
    return vocab, merges
