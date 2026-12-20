"""Step 8b: supervised fine tuning. Same model, same loss, new data format."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from generate import load
from tokenizer import Tokenizer
from train import learning_rate, make_optimizer, pick_device


def build_example(tok, user, assistant):
    prompt = tok.encode(f"<|user|>{user}<|assistant|>")
    answer = tok.encode(f"{assistant}<|end|>")
    ids = prompt + answer
    x = ids[:-1]
    y = [-100] * (len(prompt) - 1) + answer                    # -100 means "do not grade this"
    return x, y


def make_batch(examples, pad_id, device):
    longest = max(len(x) for x, _ in examples)
    xs = [x + [pad_id] * (longest - len(x)) for x, _ in examples]
    ys = [y + [-100] * (longest - len(y)) for _, y in examples]
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)           # lower than pretraining
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    device = pick_device()
    tok = Tokenizer.load("data/tokenizer.json")
    model = load("checkpoints/base.pt", device)
    rows = [json.loads(line) for line in open("data/sft.jsonl")]
    val_rows = rows[:200]
    val_answers = {r["assistant"] for r in val_rows}           # the same answer can appear in many rows
    train_rows = [r for r in rows if r["assistant"] not in val_answers]
    val = [build_example(tok, r["user"], r["assistant"]) for r in val_rows]
    data = [build_example(tok, r["user"], r["assistant"]) for r in train_rows]
    print(f"{len(data):,} examples to train on, {len(val)} kept aside for validation")
    optimizer = make_optimizer(model, args.lr)
    log, started = [], time.time()

    def val_loss():
        model.eval()
        with torch.no_grad():
            losses = [model(*make_batch(val[i:i + 50], 0, device))[1].item() for i in range(0, len(val), 50)]
        model.train()
        return sum(losses) / len(losses)

    for step in range(args.steps + 1):
        if step % 100 == 0:
            v = val_loss()
            log.append([step, v])
            print(f"step {step:5d} | val {v:.3f} | {(time.time() - started) / 60:.1f} min", flush=True)
        if step == args.steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr, warmup=50)
        x, y = make_batch(random.sample(data, args.batch_size), 0, device)
        with torch.autocast(device, torch.bfloat16, enabled=args.bf16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    # Keep the final version, not the one with the lowest loss: the loss measures how well the model
    # guesses new sentences, while we want it to follow requests, which takes longer to learn.
    torch.save({"config": vars(model.cfg), "model": model.state_dict()}, "checkpoints/chat.pt")
    Path("results/sft.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
