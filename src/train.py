"""Step 5: pretraining. The model learns to predict the next token."""
import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import SLM, Config


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():                      # Apple Silicon
        return "mps"
    return "cpu"


def get_batch(data, batch_size, context, device):
    starts = torch.randint(len(data) - context - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[s:s + context].astype(np.int64)) for s in starts])
    y = torch.stack([torch.from_numpy(data[s + 1:s + 1 + context].astype(np.int64)) for s in starts])
    return x.to(device), y.to(device)


def learning_rate(step, max_steps, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup                      # ramp up
    progress = (step - warmup) / max(1, max_steps - warmup)
    lowest = peak * 0.1
    return lowest + 0.5 * (peak - lowest) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, data, context, device, batch_size=16, max_batches=None):
    """Average loss over fixed chunks of the data, so the number is comparable on every call."""
    was_training = model.training
    model.eval()
    chunks = range((len(data) - 1) // context)
    if max_batches and len(chunks) > max_batches * batch_size:  # take chunks evenly from all the books
        wanted = max_batches * batch_size
        chunks = [i * len(chunks) // wanted for i in range(wanted)]
    total, count = 0.0, 0
    for i in range(0, len(chunks), batch_size):
        rows = [data[j * context:(j + 1) * context + 1].astype(np.int64) for j in chunks[i:i + batch_size]]
        rows = torch.from_numpy(np.stack(rows)).to(device)
        _, loss = model(rows[:, :-1], rows[:, 1:])
        total += loss.item() * len(rows)
        count += len(rows)
    model.train(was_training)                                  # leave the model as we found it
    return total / count


def make_optimizer(model, lr, weight_decay=0.1):
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    vectors = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": matrices, "weight_decay": weight_decay},
              {"params": vectors, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--data-fraction", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", help="16 bit maths, faster on recent GPUs and some CPUs")
    p.add_argument("--name", default="base")
    for field, value in asdict(Config()).items():
        p.add_argument(f"--{field.replace('_', '-')}", type=type(value), default=value)
    args = p.parse_args()

    torch.manual_seed(42)
    device = pick_device()
    cfg = Config(**{k: getattr(args, k) for k in asdict(Config())})
    train_data = np.fromfile("data/train.bin", dtype=np.uint16)
    val_data = np.fromfile("data/val.bin", dtype=np.uint16)
    train_data = train_data[:int(len(train_data) * args.data_fraction)]

    model = SLM(cfg).to(device)
    optimizer = make_optimizer(model, args.lr)
    print(f"device: {device}, parameters: {model.num_params():,}, train tokens: {len(train_data):,}")

    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    log = {"args": vars(args), "steps": [], "evals": []}
    best, started = float("inf"), time.time()

    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            train_loss = evaluate(model, train_data, cfg.context, device, max_batches=10)
            val_loss = evaluate(model, val_data, cfg.context, device)
            minutes = (time.time() - started) / 60
            log["evals"].append([step, train_loss, val_loss, minutes])
            Path(f"results/{args.name}.json").write_text(json.dumps(log))
            print(f"step {step:5d} | train {train_loss:.3f} | val {val_loss:.3f} | {minutes:.1f} min", flush=True)
            if val_loss < best:                                # keep only the best version
                best = val_loss
                torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": step,
                            "val_loss": val_loss}, f"checkpoints/{args.name}.pt")
        if step == args.steps:
            break

        lr = learning_rate(step, args.steps, args.lr, args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr

        for _ in range(args.accumulate):
            x, y = get_batch(train_data, args.batch_size, cfg.context, device)
            with torch.autocast(device, torch.bfloat16, enabled=args.bf16):
                _, loss = model(x, y)                          # 1. guess and measure the mistake
            (loss / args.accumulate).backward()                # 2. find who is responsible
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()                                       # 3. nudge the weights
        optimizer.zero_grad(set_to_none=True)                  # 4. clean up for the next step
        log["steps"].append([step, loss.item(), lr, norm.item()])

    print(f"best validation loss: {best:.3f}")


if __name__ == "__main__":
    main()
