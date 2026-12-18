"""Step 2: a byte level BPE tokenizer, written from scratch."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>"]
WORD = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
SPLIT_SPECIAL = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges):
        self.merges = merges                                   # {(left_id, right_id): new_id}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (left, right), new_id in merges.items():
            self.vocab[new_id] = self.vocab[left] + self.vocab[right]
        first = 256 + len(merges)
        self.special = {s: first + i for i, s in enumerate(SPECIAL)}
        for s, i in self.special.items():
            self.vocab[i] = s.encode()
        self.vocab_size = len(self.vocab)
        self.cache = {}

    @classmethod
    def train(cls, text, vocab_size):
        words = Counter()
        for part in SPLIT_SPECIAL.split(text):
            if part not in SPECIAL:
                words.update(WORD.findall(part))
        words = [[list(w.encode("utf-8")), n] for w, n in words.items()]

        pair_counts = Counter()
        where = defaultdict(set)                               # pair -> indexes of words containing it
        for i, (ids, n) in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += n
                where[pair].add(i)

        merges = {}
        for new_id in range(256, vocab_size - len(SPECIAL)):
            best = max(pair_counts, key=pair_counts.get)       # most frequent neighbouring pair
            merges[best] = new_id
            for i in list(where[best]):                        # only touch words that contain it
                ids, n = words[i]
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] -= n
                ids = merge(ids, best, new_id)
                words[i][0] = ids
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += n
                    where[pair].add(i)
            del pair_counts[best]
        return cls(merges)

    def encode_word(self, word):
        if word not in self.cache:
            ids = list(word.encode("utf-8"))
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                ids = merge(ids, pair, self.merges[pair])
            self.cache[word] = ids
        return self.cache[word]

    def encode(self, text):
        ids = []
        for part in SPLIT_SPECIAL.split(text):
            if part in self.special:
                ids.append(self.special[part])
            else:
                for word in WORD.findall(part):
                    ids.extend(self.encode_word(word))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps([[a, b, i] for (a, b), i in self.merges.items()]))

    @classmethod
    def load(cls, path):
        return cls({(a, b): i for a, b, i in json.loads(Path(path).read_text())})


def main():
    vocab_size = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    train_text = Path("data/train.txt").read_text(encoding="utf-8", errors="ignore")
    val_text = Path("data/val.txt").read_text(encoding="utf-8", errors="ignore")

    tok = Tokenizer.train(train_text, vocab_size)
    tok.save("data/tokenizer.json")
    for name, text in [("train", train_text), ("val", val_text)]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text                         # nothing may be lost
        np.array(ids, dtype=np.uint16).tofile(f"data/{name}.bin")
        print(f"{name}: {len(text):,} characters -> {len(ids):,} tokens "
              f"({len(text) / len(ids):.2f} characters per token)")


if __name__ == "__main__":
    main()
