"""Step 1: download the books, clean them, and split into train / validation text."""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
BOOKS = [
    "bryant-stories", "burgess-busterbrown", "carroll-alice", "edgeworth-parents",
    "austen-emma", "austen-persuasion", "austen-sense",
    "chesterton-ball", "chesterton-brown", "chesterton-thursday",
]
DATA = Path("data")


def clean(text):
    text = text.replace("\r\n", "\n")
    text = re.sub(r"^\[.*?\]", "", text.strip(), flags=re.S)   # title line like [Emma by Jane Austen 1816]
    text = text.replace("_", "")                               # _italic_ markers
    text = text.replace("``", '"').replace("''", '"')          # old style quotes
    text = re.sub(r"-{2,}", " - ", text)                       # long dashes

    paragraphs = []
    seen = set()
    for block in re.split(r"\n\s*\n", text):
        block = re.sub(r"\s+", " ", block).strip()             # join hard wrapped lines
        if len(block) < 20 or block.isupper():                 # chapter numbers, headings
            continue
        if block in seen:                                      # exact duplicates
            continue
        seen.add(block)
        paragraphs.append(block)
    return paragraphs


def main():
    DATA.mkdir(exist_ok=True)
    raw = urllib.request.urlopen(URL).read()
    books = zipfile.ZipFile(io.BytesIO(raw))

    train, val = [], []
    raw_chars = 0
    for name in BOOKS:
        text = books.read(f"gutenberg/{name}.txt").decode("latin-1")
        raw_chars += len(text)
        paragraphs = clean(text)
        cut = int(len(paragraphs) * 0.95)                      # last 5% of every book is held out
        train.append("\n\n".join(paragraphs[:cut]))
        val.append("\n\n".join(paragraphs[cut:]))

    train_text = "<|endoftext|>".join(train)
    val_text = "<|endoftext|>".join(val)
    (DATA / "train.txt").write_text(train_text, encoding="utf-8")
    (DATA / "val.txt").write_text(val_text, encoding="utf-8")
    print(f"raw characters:        {raw_chars:,}")
    print(f"train characters:      {len(train_text):,}")
    print(f"validation characters: {len(val_text):,}")


if __name__ == "__main__":
    main()
