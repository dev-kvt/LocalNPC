from collections import Counter, defaultdict
import re


_PRETOKEN_RE = re.compile(
    r"'(?i:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def _merge_pair(ids: list[int] | tuple[int, ...], pair: tuple[int, int], new_id: int) -> list[int]:
    merged: list[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[token] for token in tokens)


class BPETokenizer:
    """Byte-level Byte Pair Encoding tokenizer with optional special tokens."""

    BASE_VOCAB_SIZE = 256

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: list[str] | None = None,
    ):
        self.merges: dict[tuple[int, int], int] = dict(merges) if merges else {}
        self.vocab: dict[int, bytes] = {
            i: bytes([i]) for i in range(self.BASE_VOCAB_SIZE)
        }
        for (a, b), new_id in sorted(self.merges.items(), key=lambda item: item[1]):
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

        self.special_tokens: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        next_id = self.BASE_VOCAB_SIZE + len(self.merges)
        if special_tokens:
            for token in special_tokens:
                if token not in self.special_tokens:
                    self.special_tokens[token] = next_id
                    self.id_to_special[next_id] = token
                    next_id += 1

        self._special_re = (
            re.compile(
                "("
                + "|".join(
                    re.escape(tok)
                    for tok in sorted(self.special_tokens, key=len, reverse=True)
                )
                + ")"
            )
            if self.special_tokens
            else None
        )
        self.vocab_size = next_id

    def token_to_id(self, token: str) -> int | None:
        return self.special_tokens.get(token)

    def _rebuild_special_regex(self) -> None:
        self._special_re = (
            re.compile(
                "("
                + "|".join(
                    re.escape(tok)
                    for tok in sorted(self.special_tokens, key=len, reverse=True)
                )
                + ")"
            )
            if self.special_tokens
            else None
        )

    def add_special_tokens(self, tokens: list[str]) -> list[str]:
        """Append new atomic special tokens while keeping all existing token IDs stable."""
        added: list[str] = []
        next_id = self.vocab_size
        for token in tokens:
            if not token or token in self.special_tokens:
                continue
            self.special_tokens[token] = next_id
            self.id_to_special[next_id] = token
            added.append(token)
            next_id += 1
        if added:
            self.vocab_size = next_id
            self._rebuild_special_regex()
        return added

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 1024,
        special_tokens: list[str] | None = None,
    ) -> "BPETokenizer":
        unique_specials = list(dict.fromkeys(special_tokens or []))
        min_vocab = cls.BASE_VOCAB_SIZE + len(unique_specials)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be at least {min_vocab}; got {vocab_size}"
            )

        num_merges = vocab_size - min_vocab
        if unique_specials:
            special_re = re.compile(
                "|".join(
                    re.escape(tok)
                    for tok in sorted(unique_specials, key=len, reverse=True)
                )
            )
            segments = [seg for seg in special_re.split(text) if seg]
        else:
            segments = [text]

        word_freqs: dict[tuple[int, ...], int] = Counter(
            tuple(chunk.encode("utf-8"))
            for seg in segments
            for chunk in _PRETOKEN_RE.findall(seg)
        )

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        for word, freq in word_freqs.items():
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freq
                pair_to_words[pair].add(word)

        merges: dict[tuple[int, int], int] = {}
        for i in range(num_merges):
            if not pair_counts:
                break

            # Tie-break deterministically on lowest token pair IDs.
            best_pair, best_count = max(
                pair_counts.items(),
                key=lambda item: (item[1], -item[0][0], -item[0][1]),
            )
            if best_count < 2:
                break

            new_id = cls.BASE_VOCAB_SIZE + i
            merges[best_pair] = new_id

            affected_words = list(pair_to_words.get(best_pair, ()))
            for word in affected_words:
                freq = word_freqs.pop(word, None)
                if freq is None:
                    continue

                for pair in zip(word, word[1:]):
                    new_count = pair_counts[pair] - freq
                    if new_count > 0:
                        pair_counts[pair] = new_count
                    else:
                        del pair_counts[pair]
                for pair in set(zip(word, word[1:])):
                    words = pair_to_words.get(pair)
                    if words is not None:
                        words.discard(word)
                        if not words:
                            del pair_to_words[pair]

                new_word = tuple(_merge_pair(word, best_pair, new_id))
                word_freqs[new_word] = word_freqs.get(new_word, 0) + freq
                for pair in zip(new_word, new_word[1:]):
                    pair_counts[pair] += freq
                    pair_to_words[pair].add(new_word)

        return cls(merges=merges, special_tokens=unique_specials)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        tokens: list[int] = []
        cache: dict[str, list[int]] = {}
        sentinel = self.vocab_size

        parts = self._special_re.split(text) if self._special_re else [text]
        for part in parts:
            if not part:
                continue
            special_id = self.special_tokens.get(part)
            if special_id is not None:
                tokens.append(special_id)
                continue

            for chunk in _PRETOKEN_RE.findall(part):
                cached = cache.get(chunk)
                if cached is not None:
                    tokens.extend(cached)
                    continue

                ids = list(chunk.encode("utf-8"))
                while len(ids) >= 2:
                    best_pair = min(
                        zip(ids, ids[1:]),
                        key=lambda pair: self.merges.get(pair, sentinel),
                    )
                    new_id = self.merges.get(best_pair)
                    if new_id is None:
                        break
                    ids = _merge_pair(ids, best_pair, new_id)

                cache[chunk] = ids
                tokens.extend(ids)

        return tokens

    def decode(self, tokens: list[int]) -> str:
        out: list[str] = []
        byte_buf = bytearray()
        for token in tokens:
            special = self.id_to_special.get(token)
            if special is not None:
                if byte_buf:
                    out.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out.append(special)
            else:
                byte_buf.extend(self.vocab[token])
        if byte_buf:
            out.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def to_dict(self) -> dict:
        ordered_merges = [
            [a, b]
            for (a, b), _ in sorted(self.merges.items(), key=lambda item: item[1])
        ]
        data: dict = {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": ordered_merges,
        }
        if self.special_tokens:
            data["special_tokens"] = [
                tok for _, tok in sorted(self.id_to_special.items())
            ]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        if data.get("type") != "bpe":
            raise ValueError(f"Unsupported tokenizer type: {data.get('type')!r}")
        raw_merges = data.get("merges")
        if not isinstance(raw_merges, list):
            raise ValueError("Invalid BPE tokenizer data: 'merges' must be a list")

        merges: dict[tuple[int, int], int] = {}
        for i, pair in enumerate(raw_merges):
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(isinstance(v, int) for v in pair)
            ):
                raise ValueError(f"Invalid BPE merge entry at index {i}: {pair!r}")
            a, b = pair
            new_id = cls.BASE_VOCAB_SIZE + i
            if not (0 <= a < new_id and 0 <= b < new_id):
                raise ValueError(f"Out-of-range BPE merge entry at index {i}: {pair!r}")
            merges[(a, b)] = new_id

        special_tokens = data.get("special_tokens")
        if special_tokens is not None and (
            not isinstance(special_tokens, list)
            or not all(isinstance(t, str) for t in special_tokens)
        ):
            raise ValueError("Invalid BPE tokenizer data: 'special_tokens' must be a list of strings")

        tokenizer = cls(merges=merges, special_tokens=special_tokens)
        expected_size = data.get("vocab_size")
        if expected_size is not None and expected_size != tokenizer.vocab_size:
            raise ValueError(
                f"BPE vocab_size mismatch: expected {expected_size}, "
                f"got {tokenizer.vocab_size}"
            )
        return tokenizer
