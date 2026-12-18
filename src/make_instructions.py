"""Step 8a: turn the books into small question / answer pairs for fine tuning.

python src/make_instructions.py                  the version that works (four kinds of sentences)
python src/make_instructions.py words            our first try (a sentence with a given word)
python src/make_instructions.py words-repeat     our second try (repeat the word first)
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

# For each kind: wordings used for training, and wordings kept aside for the test.
KINDS = {
    "question": (
        ["Ask me a question.", "Write a question.", "Give me a question from a book.", "I want a question.",
         "Ask something.", "Can you write a question?", "Please ask me something.", "Show me one question."],
        ["Could you ask me a question?", "Write one question, please.", "I would like a question.",
         "Please write a question for me.", "Ask me something."]),
    "shout": (
        ["Shout something.", "Write something loud.", "Say something with excitement.", "I want a shout.",
         "Can you shout?", "Please shout at me.", "Give me something loud.", "Write one shout."],
        ["Could you shout something?", "Please write something loud.", "I would like a shout.",
         "Shout at me.", "Say something loud."]),
    "dialogue": (
        ["Write a line of dialogue.", "Make someone speak.", "Give me some dialogue.", "I want someone to speak.",
         "Let a character talk.", "Can you write dialogue?", "Please write some dialogue.", "Show me a character who can speak."],
        ["Could you write some dialogue?", "Let someone speak.", "I would like a line of dialogue.",
         "Make a character talk.", "Please give me dialogue."]),
    "statement": (
        ["Describe something.", "Write a plain sentence.", "Tell me what happened.", "I want a description.",
         "Give me a simple sentence.", "Can you describe something?", "Please tell me something.", "Show me a plain sentence."],
        ["Could you describe something?", "Write a simple sentence.", "I would like a description.",
         "Please describe what happened.", "Give me a plain sentence."]),
}
WORD_ASKS = ["Write a sentence with the word {w}.", "Use the word {w} in a sentence.",
             "Give me a sentence about {w}.", "Can you write something with {w} in it?"]
SKIP = set("""that this with from have been were they them their there then than what when where which while
would could should shall will about after again before being every other such very much more most some into
only over upon your yours mine himself herself itself themselves myself yourself these those does done must
might also ever never because without though through between against either neither however cannot itself
just even still once here like many same both each under until indeed rather quite""".split())


def kind_of(text):
    """The same rule labels the training data and grades the model."""
    text = text.strip()
    if text[:1] in "\"'" and text[-1:] in "\"'.?!" and len(re.findall(r"[\"']", text)) >= 2:
        return "dialogue"
    if '"' in text:
        return None
    return {"?": "question", "!": "shout", ".": "statement"}.get(text[-1:])


def kinds_data(text, per_kind=3000):
    pieces = defaultdict(set)
    for paragraph in text.replace("<|endoftext|>", "\n\n").split("\n\n"):
        for piece in [paragraph] + re.split(r"(?<=[.!?])\s+", paragraph):
            piece = piece.strip()
            if 20 <= len(piece) <= 140 and kind_of(piece) and (piece[0].isupper() or piece[0] in "\"'"):
                pieces[kind_of(piece)].add(piece)
    rows, test = [], []
    for kind, (train_asks, test_asks) in KINDS.items():
        found = sorted(pieces[kind])
        for answer in random.choices(found, k=per_kind):       # same amount of each kind
            rows.append({"user": random.choice(train_asks), "assistant": answer})
        test += [{"user": ask, "check": kind} for ask in test_asks for _ in range(5)]
        print(f"{kind}: {len(found):,} different answers")
    return rows, test


def words_data(text, repeat_word, per_word=12):
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("<|endoftext|>", "\n"))
    sentences = [s.strip() for s in sentences
                 if 30 <= len(s.strip()) <= 140 and s.strip()[0].isupper() and '"' not in s]
    by_word = defaultdict(list)
    for s in sentences:
        for w in set(re.findall(r"\b[a-z]{4,10}\b", s)):       # lower case only, so no names
            if w not in SKIP:
                by_word[w].append(s)
    words = sorted(w for w, found in by_word.items() if len(found) >= 8)
    random.shuffle(words)
    test_words, train_words = words[:100], words[100:]
    if repeat_word:                                            # more words, so copying beats memorising
        train_words = sorted(w for w, found in by_word.items() if len(found) >= 3 and w not in test_words)
    rows = []
    for w in train_words:
        for s in random.sample(by_word[w], min(per_word, len(by_word[w]))):
            rows.append({"user": random.choice(WORD_ASKS).format(w=w), "assistant": f"{w}: {s}" if repeat_word else s})
    test = [{"user": WORD_ASKS[i % 4].format(w=w), "check": f"word:{w}"} for i, w in enumerate(test_words)]
    return rows, test


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "kinds"
    random.seed(0)
    text = Path("data/train.txt").read_text(encoding="utf-8")
    rows, test = kinds_data(text) if task == "kinds" else words_data(text, task == "words-repeat")
    random.shuffle(rows)
    with open("data/sft.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    Path("data/sft_test.json").write_text(json.dumps(test))
    print(f"{len(rows):,} examples, {len(test)} test requests")


if __name__ == "__main__":
    main()
