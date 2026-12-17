"""
Compatibility shim allowing stock ExLlamaV3 1.7.4 and tabbyAPI to run seamlessly
when huggingface/tokenizers >= 1.0 is installed in the Python environment.

In tokenizers 1.0+, Tokenizer.from_file() returns an uncompiled builder object
without get_vocab_size / no_truncation / no_padding / encode / decode /
encode_batch_fast / decode_batch, and normalizers.Sequence no longer exposes
normalize_str(). On tokenizers < 1.0 this module is a complete no-op.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any


def _compile_normalizer_step(spec: dict[str, Any]):
    ntype = spec.get("type")
    if ntype == "NFKC":
        return lambda s: unicodedata.normalize("NFKC", s)
    if ntype == "NFD":
        return lambda s: unicodedata.normalize("NFD", s)
    if ntype == "NFC":
        return lambda s: unicodedata.normalize("NFC", s)
    if ntype == "NFKD":
        return lambda s: unicodedata.normalize("NFKD", s)
    if ntype == "StripAccents":
        return lambda s: "".join(c for c in s if unicodedata.category(c) != "Mn")
    if ntype == "Lowercase":
        return lambda s: s.lower()
    if ntype == "Strip":
        left = spec.get("strip_left", True)
        right = spec.get("strip_right", True)
        if left and right:
            return lambda s: s.strip()
        if left:
            return lambda s: s.lstrip()
        if right:
            return lambda s: s.rstrip()
        return lambda s: s
    if ntype == "Replace":
        pat = spec.get("pattern")
        content = spec.get("content", "")
        if isinstance(pat, dict) and "Regex" in pat:
            rx = pat["Regex"]
            rx_str = rx.get("pattern", "") if isinstance(rx, dict) else str(rx)
            cre = re.compile(rx_str)
            return lambda s, _cre=cre, _c=content: _cre.sub(_c, s)
        if isinstance(pat, dict) and "String" in pat:
            lit = str(pat["String"])
            return lambda s, _lit=lit, _c=content: s.replace(_lit, _c)
        if isinstance(pat, str):
            return lambda s, _lit=pat, _c=content: s.replace(_lit, _c)
        raise ValueError(f"Unsupported Replace pattern spec: {pat!r}")
    if ntype == "Sequence":
        steps = [_compile_normalizer_step(sub) for sub in spec.get("normalizers", [])]

        def _seq(s: str, _steps=steps) -> str:
            for fn in _steps:
                s = fn(s)
            return s

        return _seq
    raise ValueError(f"Unsupported normalizer spec in tokenizers 1.x compat shim: {spec!r}")


def install_tokenizers_compat() -> bool:
    """Install tokenizers 1.x -> 0.21/0.22 API compatibility wrappers if needed."""
    import tokenizers

    if hasattr(tokenizers.Tokenizer, "get_vocab_size"):
        return False

    if getattr(tokenizers, "_exl3_compat_installed", False):
        return True

    _RawTokenizer = tokenizers.Tokenizer
    _RawSequence = tokenizers.normalizers.Sequence

    class _CompatTokenizer:
        def __init__(self, raw: Any) -> None:
            self._raw = raw if isinstance(raw, _RawTokenizer) else _RawTokenizer(raw)
            self._compiled = self._raw.compile()
            self._encode_special_tokens = False

        def _recompile(self) -> None:
            self._compiled = self._raw.compile()

        @classmethod
        def from_file(cls, path: Any) -> "_CompatTokenizer":
            return cls(_RawTokenizer.from_file(path))

        @classmethod
        def from_str(cls, data: str) -> "_CompatTokenizer":
            return cls(_RawTokenizer.from_str(data))

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_CompatTokenizer":
            return cls(_RawTokenizer.from_pretrained(*args, **kwargs))

        @property
        def model(self) -> Any:
            return self._raw.model

        @property
        def encode_special_tokens(self) -> bool:
            return self._encode_special_tokens

        @encode_special_tokens.setter
        def encode_special_tokens(self, value: bool) -> None:
            self._encode_special_tokens = bool(value)

        def no_truncation(self) -> None:
            self._raw.truncation = None
            self._recompile()

        def no_padding(self) -> None:
            self._raw.padding = None
            self._recompile()

        def get_vocab_size(self, with_added_tokens: bool = True) -> int:
            if with_added_tokens:
                vocab = self._compiled.get_vocab(with_added_tokens=True)
                if vocab:
                    return max(vocab.values()) + 1
            return self._compiled.get_vocab_size(with_added_tokens=with_added_tokens)

        def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]:
            return self._compiled.get_vocab(with_added_tokens=with_added_tokens)

        def id_to_token(self, token_id: int) -> str | None:
            return self._compiled.id_to_token(token_id)

        def token_to_id(self, token: str) -> int | None:
            return self._compiled.token_to_id(token)

        def get_added_tokens_decoder(self) -> dict[int, Any]:
            return self._compiled.get_added_tokens_decoder()

        def encode(
            self,
            sequence: Any,
            pair: Any = None,
            is_pretokenized: bool = False,
            add_special_tokens: bool = True,
        ) -> Any:
            inp = (sequence, pair) if pair is not None else sequence
            return self._compiled.encode(
                inp,
                add_special_tokens=add_special_tokens,
                encode_special_tokens=self._encode_special_tokens,
            )

        def encode_batch(
            self,
            inputs: Any,
            is_pretokenized: bool = False,
            add_special_tokens: bool = True,
        ) -> list[Any]:
            return self._compiled.encode_batch(
                inputs,
                add_special_tokens=add_special_tokens,
                encode_special_tokens=self._encode_special_tokens,
            )

        def encode_batch_fast(
            self,
            inputs: Any,
            is_pretokenized: bool = False,
            add_special_tokens: bool = True,
        ) -> list[Any]:
            return self._compiled.encode_batch(
                inputs,
                add_special_tokens=add_special_tokens,
                encode_special_tokens=self._encode_special_tokens,
            )

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return self._compiled.decode(ids, skip_special_tokens=skip_special_tokens)

        def decode_batch(self, sequences: Any, skip_special_tokens: bool = True) -> list[str]:
            return [self._compiled.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

        def add_tokens(self, tokens: Any) -> int:
            n = self._raw.add_tokens(tokens)
            self._recompile()
            return n

        def add_special_tokens(self, tokens: Any) -> int:
            n = self._raw.add_special_tokens(tokens)
            self._recompile()
            return n

        def to_str(self, pretty: bool = False) -> str:
            return self._raw.to_str(pretty=pretty)

        def save(self, path: Any, pretty: bool = True) -> None:
            self._raw.save(path, pretty=pretty)

        def __getattr__(self, name: str) -> Any:
            if hasattr(self._compiled, name):
                return getattr(self._compiled, name)
            return getattr(self._raw, name)

    class _CompatNormalizerSequence:
        def __init__(self, items: list[Any]) -> None:
            self._raw = _RawSequence(items)
            # Execute the exact Rust tokenizers normalizer via a lossless byte-fallback BPE round-trip
            byte_vocab = {f"<0x{b:02X}>": b for b in range(256)}
            tok = _RawTokenizer(tokenizers.models.BPE(byte_vocab, [], byte_fallback=True))
            tok.normalizer = self._raw
            tok.decoder = tokenizers.decoders.ByteFallback()
            self._compiled = tok.compile()

        def normalize_str(self, text: str) -> str:
            enc = self._compiled.encode(text, add_special_tokens=False)
            return self._compiled.decode(enc.ids, skip_special_tokens=False)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._raw, name)

    tokenizers.Tokenizer = _CompatTokenizer  # type: ignore[assignment]
    if not hasattr(_RawSequence, "normalize_str"):
        tokenizers.normalizers.Sequence = _CompatNormalizerSequence  # type: ignore[assignment]
    tokenizers._exl3_compat_installed = True  # type: ignore[attr-defined]
    return True
