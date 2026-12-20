"""Step 6: generate text, one token at a time."""
import argparse
import time

import torch

from model import SLM, Config
from tokenizer import Tokenizer
from train import pick_device


def load(path, device):
    saved = torch.load(path, map_location=device)
    model = SLM(Config(**saved["config"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


def pick_next(logits, temperature=0.8, top_k=50, top_p=0.95):
    if temperature == 0:                                       # greedy: always the top choice
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        smallest_allowed = logits.topk(top_k).values[..., -1:]
        logits = logits.masked_fill(logits < smallest_allowed, float("-inf"))
    if top_p < 1:
        ordered, index = logits.sort(descending=True)
        probs = ordered.softmax(-1)
        outside = probs.cumsum(-1) - probs > top_p
        logits = logits.masked_fill(outside.scatter(-1, index, outside), float("-inf"))
    return torch.multinomial(logits.softmax(-1), num_samples=1)


@torch.no_grad()
def generate(model, ids, max_new=150, stop=None, use_cache=True, **sampling):
    device = next(model.parameters()).device
    ids = torch.tensor([ids], device=device)
    max_new = min(max_new, model.cfg.context - ids.shape[1])   # stay inside the context window
    caches = [{} for _ in model.blocks] if use_cache else None
    new = ids
    for _ in range(max_new):
        logits, _ = model(new if use_cache else ids, caches=caches)
        token = pick_next(logits[:, -1], **sampling)
        if token.item() == stop:
            break
        ids = torch.cat([ids, token], dim=1)
        new = token                                            # with a cache, feed only the new token
    return ids[0].tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--model", help="default: base.pt, or chat.pt with --chat")
    p.add_argument("--chat", action="store_true", help="use the instruction format")
    p.add_argument("--max-new", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    tok = Tokenizer.load("data/tokenizer.json")
    path = args.model or ("checkpoints/chat.pt" if args.chat else "checkpoints/base.pt")
    model = load(path, pick_device())
    prompt = f"<|user|>{args.prompt}<|assistant|>" if args.chat else args.prompt
    prompt_ids = tok.encode(prompt)
    stop = tok.special["<|end|>" if args.chat else "<|endoftext|>"]

    started = time.time()
    ids = generate(model, prompt_ids, args.max_new, stop, not args.no_cache,
                   temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    seconds = time.time() - started
    print(tok.decode(ids[len(prompt_ids):] if args.chat else ids))
    made = len(ids) - len(prompt_ids)
    print(f"\n[{made} tokens, {made / seconds:.0f} tokens per second]")


if __name__ == "__main__":
    main()
