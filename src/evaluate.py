"""Step 7: measure everything, and write the numbers to results/eval.json."""
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from generate import generate, load
from make_instructions import kind_of
from quantize import quantized_copy
from tokenizer import Tokenizer
from train import evaluate


def counting_baselines(train, val, vocab):
    """How well can we guess with simple counting and no neural network?"""
    single = np.bincount(train, minlength=vocab) + 1.0
    single_p = single / single.sum()
    pairs = Counter(zip(train[:-1].tolist(), train[1:].tolist()))
    first = np.bincount(train[:-1], minlength=vocab)
    unigram = -np.log(single_p[val[1:]]).mean()
    strength = 50                                              # lean on single counts for rare pairs
    bigram = np.mean([-math.log((pairs[(a, b)] + strength * single_p[b]) / (first[a] + strength))
                      for a, b in zip(val[:-1].tolist(), val[1:].tolist())])
    return float(unigram), float(bigram)


def followed(answer, check):
    if check.startswith("word:"):
        sentence = answer.split(":", 1)[-1]                    # do not count a repeated word
        return bool(re.search(rf"\b{check[5:]}", sentence, re.I))
    return kind_of(answer) == check


def instruction_score(model, tok, test, device):
    """Did the model do what we asked? Did it stop by itself?"""
    torch.manual_seed(0)
    right = stopped = 0
    samples = []
    for row in test:
        prompt = tok.encode(f"<|user|>{row['user']}<|assistant|>")
        ids = generate(model, prompt, max_new=80, stop=tok.special["<|end|>"], temperature=0.7)
        answer = tok.decode(ids[len(prompt):])
        ok = followed(answer, row["check"])
        right += ok
        stopped += len(ids) - len(prompt) < 80
        samples.append([row["user"], row["check"], answer, ok])
    return {"followed": right, "stopped": stopped, "samples": samples}


def speed(model, tok, use_cache):
    """Tokens per second. Runs five times and returns the middle result, because timings jump around."""
    prompt = tok.encode("Once upon a time there was a little")
    results = []
    for _ in range(5):
        torch.manual_seed(0)
        started = time.time()
        ids = generate(model, prompt, max_new=240, use_cache=use_cache)
        results.append((len(ids) - len(prompt)) / (time.time() - started))
    return sorted(results)[2]


def main():
    device = "cpu"
    tok = Tokenizer.load("data/tokenizer.json")
    train = np.fromfile("data/train.bin", dtype=np.uint16)
    val = np.fromfile("data/val.bin", dtype=np.uint16)
    test = json.loads(Path("data/sft_test.json").read_text())
    base, chat = load("checkpoints/base.pt", device), load("checkpoints/chat.pt", device)
    context = base.cfg.context
    out = {}

    unigram, bigram = counting_baselines(train, val, tok.vocab_size)
    out["loss"] = {"random guess": math.log(tok.vocab_size), "single token counts": unigram,
                   "pair counts": bigram, "our model": evaluate(base, val, context, device)}
    out["instructions"] = {"base": instruction_score(base, tok, test, device),
                           "chat": instruction_score(chat, tok, test, device)}
    speed(base, tok, True)                                     # warm up
    out["speed"] = {"cache": speed(base, tok, True), "no cache": speed(base, tok, False)}
    out["quantize"] = {"32 bit": [base.num_params() * 4, out["loss"]["our model"]]}
    for bits in (8, 4, 3, 2):
        model, size = quantized_copy(load("checkpoints/base.pt", device), bits)
        out["quantize"][f"{bits} bit"] = [size, evaluate(model.eval(), val, context, device)]

    Path("results/eval.json").write_text(json.dumps(out, indent=1))
    for key in ("loss", "speed", "quantize"):
        print(key, json.dumps(out[key], indent=2))
    for name, r in out["instructions"].items():
        print(f"{name}: followed {r['followed']}, stopped {r['stopped']}, out of {len(test)}")


if __name__ == "__main__":
    main()
