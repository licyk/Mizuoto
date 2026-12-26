"""Helpers that run the same tokenizer code on ``tokenizers`` 0.20+ and 1.0+.

``tokenizers`` 1.0 splits an editable ``Tokenizer`` from an immutable ``CompiledTokenizer`` that runs
``encode`` / ``decode`` and vocabulary lookups, and replaces ``ByteLevel`` and ``Metaspace`` pre-tokenisers
with ``BPE(byte_level=True)`` and ``Tokenizer.piece_normalizer``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def tokenizers_v1() -> bool:
    from tokenizers import __version__

    return int(__version__.split(".")[0]) >= 1


def compile_tokenizer(tokenizer: Any) -> Any:
    """The object that encodes, decodes and answers vocabulary lookups for a configured ``Tokenizer``."""
    return tokenizer.compile() if tokenizers_v1() else tokenizer


def encode_tokens(compiled: Any, text: str, add_special_tokens: bool = True) -> list[str]:
    """Token strings of an encoding, without special tokens the model adds itself."""
    if tokenizers_v1():
        return [compiled.id_to_token(tid) or "" for tid in compiled.encode(text, add_special_tokens=add_special_tokens).ids]
    return compiled.encode(text, add_special_tokens=add_special_tokens).tokens


def byte_alphabet() -> list[str]:
    """GPT-2's 256 byte-level characters in order (``ByteLevel.alphabet()`` in ``tokenizers`` 0.x)."""
    n = 0
    chars: list[str] = []
    for b in range(256):
        if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
            chars.append(chr(b))
        else:
            chars.append(chr(256 + n))
            n += 1
    return chars


def set_metaspace(tokenizer: Any, replacement: str, prepend_scheme: str) -> None:
    """A ``Metaspace`` piece rewrite with ``split=False`` and single-space matching (0.x's default)."""
    if tokenizers_v1():
        from tokenizers import piece_normalizers

        tokenizer.piece_normalizer = piece_normalizers.Metaspace(replacement=replacement, prepend=prepend_scheme, whitespace_match="only_space")
    else:
        tokenizer.pre_tokenizer = metaspace_cls()(replacement=replacement, prepend_scheme=prepend_scheme, split=False)


def metaspace_cls() -> Any:
    from tokenizers import pre_tokenizers

    return getattr(pre_tokenizers, "Metaspace")  # noqa: B009 -- removed in tokenizers 1.0


def byte_level_pre_tokenizer_cls() -> Any:
    from tokenizers import pre_tokenizers

    return getattr(pre_tokenizers, "ByteLevel")  # noqa: B009 -- removed in tokenizers 1.0


def byte_level_post_processor_cls() -> Any:
    from tokenizers import processors

    return getattr(processors, "ByteLevel")  # noqa: B009 -- removed in tokenizers 1.0
