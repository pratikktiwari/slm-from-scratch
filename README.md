# slm-from-scratch

A small language model, built and trained from scratch in plain PyTorch: tokenizer, transformer, pretraining, text generation, instruction fine tuning, evaluation and quantization.

## Run it

```bash
pip install -r requirements.txt

python src/prepare_data.py                 # download and clean ten public domain books
python src/tokenizer.py                    # train the BPE tokenizer
python src/train.py --bf16 --steps 1600    # pretrain (remove --bf16 if it fails or is slower)
python src/generate.py "Once upon a time"

python src/make_instructions.py            # build the fine tuning data
python src/sft.py                          # fine tune
python src/generate.py --chat "Ask me a question."

python src/evaluate.py                     # writes results/eval.json
```

Run everything from the root of the repo. The scripts pick CUDA, then Apple Silicon, then CPU.

## The small experiments

These make the learning rate and overfitting charts.

```bash
SMALL="--dim 128 --layers 3 --heads 4 --hidden 352"
for lr in 0.00003 0.003 0.3; do
  python src/train.py $SMALL --steps 300 --warmup 30 --eval-every 25 --lr $lr --name lr_$lr
done
python src/train.py $SMALL --steps 1200 --warmup 30 --eval-every 50 --lr 0.003 --dropout 0 --data-fraction 0.04 --name overfit

python tools/make_assets.py                # redraws every picture in assets/
```

The two fine tuning tries that failed are still in the code, as `python src/make_instructions.py words` and `python src/make_instructions.py words-repeat`. We trained them for 1500 and 2000 steps (`src/sft.py --steps ...`). Their answers are in `results/sft_try_1.json` and `results/sft_try_2.json`.

## What is where

| Path | What it is |
| --- | --- |
| `src/hello_training.py` | training a model with one weight |
| `src/prepare_data.py` | download, clean and split the text |
| `src/tokenizer.py` | byte pair encoding |
| `src/attention_by_hand.py` | attention, line by line |
| `src/model.py` | the transformer |
| `src/train.py` | pretraining loop |
| `src/generate.py` | sampling and the KV cache |
| `src/make_instructions.py`, `src/sft.py` | instruction fine tuning |
| `src/evaluate.py`, `src/quantize.py` | measurements |
| `tools/make_assets.py` | draws the SVGs for the blog, not needed for the model |
| `results/` | logs from our runs |
| `assets/` | diagrams and charts |

Data and checkpoints are not in the repo. The scripts create them.

The books come from the Project Gutenberg selection in [nltk_data](https://github.com/nltk/nltk_data).
