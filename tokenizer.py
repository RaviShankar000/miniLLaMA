"""
Character-level tokenizer for Tiny Shakespeare.
"""

from typing import List, Optional

DEFAULT_VOCAB = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


class CharTokenizer:
    def __init__(self, text_or_vocab: Optional[str] = None):
        if text_or_vocab is None:
            self.chars = list(DEFAULT_VOCAB)
        elif len(set(text_or_vocab)) == len(text_or_vocab) and len(text_or_vocab) == 65:
            self.chars = sorted(list(text_or_vocab))
        else:
            self.chars = sorted(list(set(text_or_vocab)))

        self.vocab_size = len(self.chars)
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for i, c in enumerate(self.chars)}

    def encode(self, text: str) -> List[int]:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, indices: List[int]) -> str:
        return "".join([self.idx_to_char.get(int(i), "") for i in indices])

    def __len__(self) -> int:
        return self.vocab_size
