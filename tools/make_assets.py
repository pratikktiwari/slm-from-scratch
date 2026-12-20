"""Draws every SVG used in the blog. Charts read the real numbers from results/*.json."""
import array
import json
import math
import random
import sys
import textwrap
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))    # the model code lives in src/
from tokenizer import Tokenizer, merge

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TINT = {BLUE: "#e4effb", ORANGE: "#fdebe1", AQUA: "#dcf6f0", YELLOW: "#fdf2d9", "#999999": "#f1f1f1"}
INK, GREY, LINE = "#191919", "#666666", "#e4e4e4"
OUT = Path("assets")


def n(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def text(x, y, s, size=15, color=INK, anchor="start", weight=400, mono=False, extra=""):
    family = ' font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"' if mono else ""
    return (f'<text x="{n(x)}" y="{n(y)}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{family} {extra}>{escape(s)}</text>')


def rect(x, y, w, h, fill, stroke="none", r=6, extra=""):
    return (f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{r}" fill="{fill}" '
            f'stroke="{stroke}" {extra}/>')


def line(x1, y1, x2, y2, color=LINE, w=1, extra=""):
    return f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" stroke="{color}" stroke-width="{w}" {extra}/>'


def path(d, color, w=2, extra="", fill="none"):
    return f'<path d="{d}" stroke="{color}" stroke-width="{w}" fill="{fill}" stroke-linecap="round" stroke-linejoin="round" {extra}/>'


def chip(x, y, s, color=BLUE, w=None, h=34, size=15):
    w = w or len(s) * size * 0.605 + 18
    return rect(x, y, w, h, TINT[color], color) + text(x + w / 2, y + h / 2 + size * 0.35, s, size, anchor="middle", mono=True), w


def during(start, end, total, body, rest=0):
    """Show `body` only between start and end seconds of a loop that lasts `total` seconds."""
    if start <= 0:
        times, values = [0, end / total], [1, 0]
    elif end >= total:
        times, values = [0, start / total], [0, 1]
    else:
        times, values = [0, start / total, end / total], [0, 1, 0]
    a = (f'<animate attributeName="opacity" dur="{total}s" repeatCount="indefinite" calcMode="discrete" '
         f'keyTimes="{";".join(f"{t:.4f}" for t in times)}" values="{";".join(map(str, values))}"/>')
    return f'<g opacity="{rest}">{body}{a}</g>'


def save(name, w, h, title, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
           f'font-family="system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif">'
           f'<title>{escape(title)}</title><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
           f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{GREY}"/></marker></defs>'
           + rect(0.5, 0.5, w - 1, h - 1, "#ffffff", LINE, 12) + body + "</svg>\n")
    (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")


def show(tok, i):
    return tok.decode([i]).replace(" ", "␣").replace("\n", "↵")


# ---------------------------------------------------------------- text pictures

def tensor():
    rows = [[3, 7, 1, 5], [8, 2, 6, 4], [0, 9, 3, 7]]
    c, b = 38, ""

    def grid(x, y, values, first=ORANGE, behind=False):
        g = ""
        for r, row in enumerate(values):
            color = first if r == 0 else BLUE
            for q, v in enumerate(row):
                g += rect(x + q * c, y + r * c, c - 4, c - 4, TINT[color], color, 5)
                if not behind:
                    g += text(x + q * c + (c - 4) / 2, y + r * c + 23, str(v), 15, anchor="middle", mono=True)
        return g

    for x, name, what, shape, use in [
            (40, "1D tensor", "a list", "shape (4)", "one token"),
            (320, "2D tensor", "a table", "shape (3, 4)", "one piece of text"),
            (600, "3D tensor", "a stack of tables", "shape (2, 3, 4)", "a batch of texts")]:
        b += text(x, 40, name, 16, weight=600) + text(x + 84, 40, what, 15, GREY)
        b += text(x, 258, shape, 14, mono=True) + text(x, 282, f"In this post: {use}", 14, GREY)
    b += grid(40, 112, rows[:1])
    b += grid(320, 74, rows)
    b += grid(656, 74, rows, BLUE, behind=True)                # the table at the back
    b += rect(594, 104, 4 * c + 8, 3 * c + 8, "#ffffff", "none", 8)
    b += grid(600, 110, rows)
    save("tensor", 900, 304, "A list is a 1D tensor, a table is a 2D tensor and a stack of tables is a 3D tensor", b)


def gradient():
    X, Y = (lambda w: 80 + w * 52), (lambda loss: 310 - loss * 1.55)
    b = text(40, 36, "How the loss depends on the weight", 16, weight=600)
    b += line(80, 310, 510, 310, "#bdbdbd", 1.5) + line(80, 310, 80, 70, "#bdbdbd", 1.5)
    for w in (0, 2, 4, 6, 8):
        b += text(X(w), 332, str(w), 13, GREY, "middle")
    for v in (0, 50, 100, 150):
        b += text(70, Y(v) + 5, str(v), 13, GREY, "end")
    b += text(295, 356, "weight", 14, GREY, "middle") + text(40, 60, "loss", 14, GREY)
    b += path("M" + " L".join(f"{n(X(i / 20))} {n(Y((3 * i / 20 - 12) ** 2))}" for i in range(0, 161)), BLUE, 3)
    b += line(X(0), Y(144), X(1.9), Y(144 - 72 * 1.9), ORANGE, 3, 'stroke-dasharray="7 5" stroke-linecap="round"')
    b += f'<circle cx="{X(0)}" cy="{n(Y(144))}" r="7" fill="{ORANGE}" stroke="#ffffff" stroke-width="2"/>'
    b += text(X(0) + 16, Y(144) + 2, "start: weight 0, loss 144", 14)
    b += text(X(1.3), Y(96), "dashed line: the slope at the start", 14) + text(X(1.3), Y(96) + 20, "gradient = -72", 14, weight=600)
    b += f'<circle cx="{X(4)}" cy="{Y(0)}" r="7" fill="{AQUA}" stroke="#ffffff" stroke-width="2"/>'
    b += text(X(4), Y(0) - 60, "goal:", 14, anchor="middle") + text(X(4), Y(0) - 42, "weight 4, loss 0", 14, anchor="middle")

    # close-up of the first 0.01
    b += rect(560, 56, 304, 276, "#fafafa", LINE, 10) + text(580, 84, "Close-up of the starting point", 14, weight=600)
    x0, y0, x1, y1 = 640, 126, 780, 236
    b += line(x0, y0, x0, y1, GREY, 1.5, 'stroke-dasharray="4 4"') + line(x0, y1, x1, y1, GREY, 1.5, 'stroke-dasharray="4 4"')
    b += line(x0, y0, x1, y1, ORANGE, 3)
    for x, y in ((x0, y0), (x1, y1)):
        b += f'<circle cx="{x}" cy="{y}" r="6" fill="{ORANGE}" stroke="#ffffff" stroke-width="2"/>'
    b += text(x0 + 12, y0 - 4, "144", 14, mono=True) + text(x1 + 10, y1 + 5, "143.28", 14, mono=True)
    b += text(x0 - 10, 186, "-0.72", 14, anchor="end", mono=True) + text(710, 258, "+0.01", 14, anchor="middle", mono=True)
    b += text(712, 306, "-0.72 / 0.01 = -72", 16, anchor="middle", weight=600, mono=True)
    save("gradient", 900, 376, "The gradient is the slope of the loss curve at the current weight, which is -72 at the start", b)


def data_split():
    book = Path("data/train.txt").read_text(encoding="utf-8").split("<|endoftext|>")[2]        # Alice in Wonderland
    lines = textwrap.wrap(" ".join(book.split("\n\n")[1:12]), 70)[:20]                         # 1 line of 20 is 5%
    x, y, w, lh, gap, total = 40, 62, 540, 17, 34, 8

    def animate(attr, times, values):
        return (f'<animate attributeName="{attr}" dur="{total}s" repeatCount="indefinite" '
                f'keyTimes="{times}" values="{values}"/>')

    def fade_in(body, start, end):
        return f'<g>{body}{animate("opacity", f"0;{start};{end};0.96;1", "0;0;1;1;0")}</g>'

    def fade_out(body, start, end):
        return f'<g opacity="0">{body}{animate("opacity", f"0;{start};{end};0.96;1", "1;1;0;0;1")}</g>'

    cut = y + 19 * lh + 8.5
    b = fade_out(text(x, 38, "All the text", 16, weight=600), 0.34, 0.4) + fade_in(text(x, 38, "Split into two parts", 16, weight=600), 0.4, 0.46)
    b += fade_out(rect(x, y, w, 20 * lh + 14, "#fafafa", "#bdbdbd", 10), 0.3, 0.42)
    b += fade_in(rect(x, y, w, 19 * lh + 12, TINT[BLUE], BLUE, 10), 0.3, 0.42)
    for i, s in enumerate(lines[:19]):
        b += text(x + 16, y + 20 + i * lh, s, 13)
    last = fade_in(rect(x, cut - 8, w, 30, TINT[ORANGE], ORANGE, 8), 0.39, 0.46) + text(x + 16, y + 20 + 19 * lh, lines[19], 13)
    move = (f'<animateTransform attributeName="transform" type="translate" dur="{total}s" repeatCount="indefinite" '
            f'calcMode="spline" keySplines="0 0 1 1;0.4 0 0.2 1;0 0 1 1;0.4 0 0.2 1" '
            f'keyTimes="0;0.32;0.46;0.96;1" values="0 0;0 0;0 {gap};0 {gap};0 0"/>')
    b += f'<g transform="translate(0 {gap})">{last}{move}</g>'
    x2 = animate("x2", "0;0.14;0.26;1", f"{x - 12};{x - 12};{x + w + 12};{x + w + 12}")
    b += fade_out(f'<line x1="{x - 12}" y1="{cut}" x2="{x + w + 12}" y2="{cut}" stroke="{INK}" stroke-width="2" stroke-dasharray="7 5">{x2}</line>', 0.32, 0.4)
    labels = ""
    for yy, color, name, size, use in [(y + 130, BLUE, "Training set (95%)", "4.3 million characters", "The model learns from this."),
                                       (cut + gap - 12, ORANGE, "Validation set (5%)", "239,000 characters", "Only used for testing.")]:
        labels += text(x + w + 28, yy, name, 17, weight=600) + text(x + w + 28, yy + 24, size, 14)
        labels += text(x + w + 28, yy + 45, use, 14, GREY) + rect(x + w + 12, yy - 14, 4, 64, color, r=2)
    b += fade_in(labels, 0.46, 0.54)
    save("data-split", 900, 476, "A page of text is cut near the end: the first 95% becomes the training set, the last 5% the validation set", b)


def neural_network():
    # a real network with 3 inputs, 4 hidden nodes and 1 output, trained for one step
    inputs, answer, rate = [0.5, 0.9, 0.2], 1.0, 0.35
    w1 = [[0.8, -0.3, 0.5, 0.2], [0.3, 0.6, -0.5, 0.9], [-0.6, 0.4, 0.7, 0.3]]
    w2 = [0.5, -0.4, 0.3, 0.2]

    def forward(a, c):
        hidden = [math.tanh(sum(v * a[i][j] for i, v in enumerate(inputs))) for j in range(4)]
        return hidden, sum(h * c[j] for j, h in enumerate(hidden))

    hidden, guess = forward(w1, w2)
    slope = 2 * (guess - answer)                               # gradient of (guess - answer) ** 2
    new1 = [[w1[i][j] - rate * slope * w2[j] * (1 - hidden[j] ** 2) * inputs[i] for j in range(4)] for i in range(3)]
    new2 = [w2[j] - rate * slope * hidden[j] for j in range(4)]
    better = forward(new1, new2)[1]

    total = 13
    ins, mids, out = [(110, 130 + i * 80) for i in range(3)], [(300, 90 + j * 80) for j in range(4)], (490, 210)

    def animate(attr, times, values, mode="linear"):
        keys = ";".join(f"{t / total:.4f}" for t in times)
        return (f'<animate attributeName="{attr}" dur="{total}s" repeatCount="indefinite" calcMode="{mode}" '
                f'keyTimes="{keys}" values="{";".join(map(str, values))}"/>')

    def edge(p, q, old, new):
        def color(w):
            return BLUE if w >= 0 else ORANGE
        size = [n(1 + 6 * abs(w)) for w in (old, new)]
        grow = animate("stroke-width", [0, 6, 7.5, 12.8, total], [size[0], size[0], size[1], size[1], size[0]])
        tint = animate("stroke", [0, 6.8, 12.9, total], [color(old), color(new), color(old), color(old)], "discrete")
        return (f'<line x1="{p[0]}" y1="{p[1]}" x2="{q[0]}" y2="{q[1]}" stroke="{color(new)}" stroke-width="{size[1]}" '
                f'stroke-opacity="0.45">{grow}{tint}</line>')

    def pulse(p, q, starts):
        times, xs, ys, seen = [0], [p[0]], [p[1]], [0]
        for t in starts:
            times += [t, t + 0.01, t + 1.2, t + 1.21]
            xs += [p[0], p[0], q[0], p[0]]
            ys += [p[1], p[1], q[1], p[1]]
            seen += [0, 1, 1, 0]
        times, xs, ys, seen = times + [total], xs + [p[0]], ys + [p[1]], seen + [0]
        return (f'<circle cx="{p[0]}" cy="{p[1]}" r="5" fill="{INK}" opacity="0">{animate("cx", times, xs)}'
                f'{animate("cy", times, ys)}{animate("opacity", times, seen)}</circle>')

    def phase(start, end, body, rest=0):
        return during(start, end, total, body, rest)

    b = "".join(edge(ins[i], mids[j], w1[i][j], new1[i][j]) for i in range(3) for j in range(4))
    b += "".join(edge(mids[j], out, w2[j], new2[j]) for j in range(4))
    b += "".join(pulse(p, q, [0.6, 7.9]) for p in ins for q in mids) + "".join(pulse(p, out, [2.0, 9.2]) for p in mids)
    for (x, y), v in zip(ins, inputs):
        b += f'<circle cx="{x}" cy="{y}" r="24" fill="#ffffff" stroke="{INK}" stroke-width="2"/>' + text(x, y + 5, str(v), 14, anchor="middle", mono=True)
    for x, y in mids:
        b += f'<circle cx="{x}" cy="{y}" r="20" fill="#ffffff" stroke="{INK}" stroke-width="2"/>'
    b += f'<circle cx="{out[0]}" cy="{out[1]}" r="30" fill="#ffffff" stroke="{AQUA}" stroke-width="3"/>'
    b += phase(3.2, 7.6, text(out[0], out[1] + 5, f"{guess:.2f}", 16, anchor="middle", mono=True, weight=700))
    b += phase(10.4, total, text(out[0], out[1] + 5, f"{better:.2f}", 16, anchor="middle", mono=True, weight=700), 1)
    b += text(out[0], out[1] + 54, "right answer", 13, GREY, "middle") + text(out[0], out[1] + 74, f"{answer:.2f}", 15, anchor="middle", mono=True)
    for x, s in [(110, "input"), (300, "hidden layer"), (490, "output")]:
        b += text(x, 46, s, 14, GREY, "middle")
    steps = [("1. Numbers go in", 0, 2.0), ("2. Each line multiplies by its weight", 2.0, 3.2), ("3. A guess comes out", 3.2, 6),
             ("4. The weights are adjusted", 6, 7.8), ("5. The next guess is better", 7.8, total)]
    for k, (s, start, end) in enumerate(steps):
        y = 118 + k * 44
        b += phase(start, end, rect(584, y - 21, 292, 32, TINT[YELLOW], YELLOW, 8)) + text(598, y, s, 15)
    b += text(40, 384, "Every line is one weight. A thicker line is a bigger weight, blue is positive and orange is negative.", 14, GREY)
    save("neural-network", 900, 408, "Numbers flow through a small neural network, a guess comes out, the weights change and the next guess is better", b)
    print(f"neural network: guess {guess:.3f} -> {better:.3f}")


def batch(tok):
    data = array.array("H", Path("data/train.bin").read_bytes())
    context, rows, colors = 8, 4, [BLUE, ORANGE, AQUA, YELLOW]
    rng, picks = random.Random(5), []
    while len(picks) < rows:                                   # random pieces, skipping ones that are hard to draw
        start = rng.randrange(len(data) - context)
        words = [show(tok, i) for i in data[start:start + context]]
        apart = all(abs(start - other) > len(data) * 0.1 for other, _ in picks)
        if apart and max(map(len, words)) <= 9 and "\u21b5" not in "".join(words):
            picks.append((start, words))

    total, x0, y0, cw, rh = 13, 172, 182, 86, 44
    right, bottom = x0 + context * cw, y0 + rows * rh

    def fade(body, start):
        a, z = start / total, (start + 0.5) / total
        return (f'<g>{body}<animate attributeName="opacity" dur="{total}s" repeatCount="indefinite" '
                f'keyTimes="0;{a:.4f};{z:.4f};0.97;1" values="0;0;1;1;0"/></g>')

    b = text(40, 36, f"The training data, one long line of {len(data):,} tokens", 15, weight=600)
    b += rect(40, 52, 820, 26, "#eeeeee", "none", 5)
    b += text(40, 98, "start", 13, GREY) + text(860, 98, "end", 13, GREY, "end")
    for r, (start, words) in enumerate(picks):
        t, color, y = 0.6 + r * 1.3, colors[r], y0 + r * rh
        mark = 40 + 820 * start / len(data)
        b += fade(rect(mark - 7, 46, 14, 38, color, "#ffffff", 4, 'stroke-width="2"'), t)
        row = "".join(chip(x0 + q * cw, y, w, color, cw - 6, rh - 8, 13)[0] for q, w in enumerate(words))
        slide = (f'<animateTransform attributeName="transform" type="translate" dur="{total}s" repeatCount="indefinite" '
                 f'keyTimes="0;{(t + 0.4) / total:.4f};{(t + 1) / total:.4f};1" values="0 -24;0 -24;0 0;0 0"/>')
        b += fade(f"<g>{row}{slide}</g>", t + 0.4)
    arrow = 'marker-start="url(#a)" marker-end="url(#a)"'
    b += fade(line(x0, y0 - 16, right - 6, y0 - 16, INK, 1.5, arrow)
              + text((x0 + right) / 2, y0 - 28, f"context length = {context}: how many tokens are in each piece", 15, anchor="middle", weight=600), 6.2)
    b += fade(line(x0 - 18, y0, x0 - 18, bottom - 8, INK, 1.5, arrow)
              + text(x0 - 32, (y0 + bottom) / 2 - 14, "batch size = 4", 15, anchor="end", weight=600)
              + text(x0 - 32, (y0 + bottom) / 2 + 8, "pieces at once", 14, GREY, "end"), 7.6)
    b += fade(text(40, bottom + 34, "This example has the shape (4, 8). The real settings are 16 pieces of 256 tokens, so the shape is (16, 256).", 14, GREY), 9)
    save("batch", 900, bottom + 56, "Random pieces are picked from the training data and stacked into rows: the row length is the context length and the number of rows is the batch size", b)


def tokenize(tok):
    s = "Once upon a time there was a little rabbit."
    ids = tok.encode(s)
    b = text(40, 44, "The text", 14, GREY) + text(40, 74, s, 20)
    b += text(40, 122, "What the tokenizer makes of it (␣ is a space)", 14, GREY)
    x = 40
    colors = [BLUE, ORANGE, AQUA]
    for k, i in enumerate(ids):
        c, w = chip(x, 138, show(tok, i), colors[k % 3], size=14)
        b += c + line(x + w / 2, 176, x + w / 2, 200, GREY, 1, 'marker-end="url(#a)"')
        b += text(x + w / 2, 222, str(i), 14, anchor="middle", mono=True)
        x += w + 7
    b += text(40, 258, "What the model sees: only these numbers", 14, GREY)
    save("tokenize", max(900, int(x + 33)), 280, "A sentence is split into tokens and every token becomes a number", b)


def bpe(tok):
    ids = list(" little".encode())
    rows = [(ids, None)]
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]), key=lambda p: tok.merges.get(p, 1e9))
        if pair not in tok.merges:
            break
        ids = merge(ids, pair, tok.merges[pair])
        rows.append((ids, tok.merges[pair]))
    step, total = 1.2, 1.2 * len(rows) + 2.5
    h = 70 + 48 * len(rows)
    b = text(40, 38, "Building the token “␣little” one merge at a time", 16, weight=600)
    for r, (ids, new) in enumerate(rows):
        x, y, row = 250, 62 + 48 * r, ""
        row += text(40, y + 22, "start with letters" if r == 0 else f"merge no. {new - 255}", 14, GREY)
        for i in ids:
            c, w = chip(x, y, show(tok, i), ORANGE if i == new else BLUE)
            row += c
            x += w + 8
        b += row if r == 0 else during(r * step, total, total, row, rest=1)
    save("bpe", 900, h, "Byte pair encoding joins letters into bigger and bigger pieces", b)


def shift(tok):
    ids = tok.encode("Once upon a time there was a")
    b = text(40, 50, "input x", 15, weight=600) + text(40, 156, "target y", 15, weight=600)
    x, total = 140, len(ids) + 0.5
    for k in range(len(ids) - 1):
        a, c = show(tok, ids[k]), show(tok, ids[k + 1])
        w = max(len(a), len(c)) * 9.1 + 18
        b += chip(x, 28, a, BLUE, w)[0] + chip(x, 134, c, ORANGE, w)[0]
        b += line(x + w / 2, 68, x + w / 2, 126, GREY, 1.5, 'marker-end="url(#a)"')
        b += during(k, k + 1 if k < len(ids) - 2 else total, total,
                    rect(x - 5, 20, w + 10, 156, "none", INK, 10, 'stroke-width="2"'))
        x += w + 14
    b += text(40, 208, "One short piece of text gives us eight small exams. At every position the question is the same: what comes next?", 14, GREY)
    save("shift", 900, 230, "The target is the input moved one step to the left", b)


def attention():
    words = ["The", "little", "rabbit", "ran", "because", "it", "was", "afraid"]
    weight = [4, 11, 62, 9, 6, 8]
    xs, x = [], 60
    b = text(40, 40, "Building a new meaning for “it”", 16, weight=600)
    for k, w in enumerate(words):
        cw = len(w) * 9.6 + 24
        later = k > 5
        c, _ = chip(x, 210, w, "#999999" if later else ORANGE if k == 5 else BLUE, cw, 38, 16)
        b += f'<g opacity="{0.45 if later else 1}">{c}</g>'
        xs.append(x + cw / 2)
        x += cw + 16
    total = 9
    for k in range(5):
        mid, top = (xs[k] + xs[5]) / 2, 200 - (xs[5] - xs[k]) * 0.42
        d = f"M{n(xs[5])} 206 C{n(xs[5])} {n(top)} {n(xs[k])} {n(top)} {n(xs[k])} 206"
        b += during(0.6 + k * 0.9, total, total, path(d, BLUE, 1 + weight[k] / 7, 'stroke-opacity="0.65"'), rest=1)
    for k in range(6):
        b += during(0.6 + k * 0.9, total, total,
                    text(xs[k], 274, f"{weight[k]}%", 15, anchor="middle", weight=600 if weight[k] > 50 else 400), rest=1)
    b += text(xs[6] - 24, 274, "not visible yet", 13, GREY)
    b += text(40, 312, "The percentages show how much attention “it” pays to each word. They are made up for this example.", 14, GREY)
    save("attention", 900, 334, "The word it pays most attention to the word rabbit", b)


def softmax_steps():
    scores = [2, 1, 0, -1]
    powers = [math.exp(v) for v in scores]
    total = sum(powers)
    b = text(40, 36, "Softmax turns any list of scores into percentages", 16, weight=600)
    columns = [(40, "Scores", "any numbers, even negative"), (300, "1. Raise e to each score", "every result is above 0"),
               (600, "2. Divide by the total", "now they add up to 100%")]
    for x, name, note in columns:
        b += text(x, 78, name, 15, weight=600) + text(x, 98, note, 13, GREY)
    zero = 104
    b += line(zero, 114, zero, 270, "#bdbdbd", 1.5)
    for k, (score, power) in enumerate(zip(scores, powers)):
        y, w = 120 + k * 38, score * 36
        b += rect(min(zero, zero + w), y, max(2, abs(w)), 22, ORANGE if score < 0 else BLUE, r=3)
        b += text(zero + max(w, 0) + 10, y + 16, str(score), 15, mono=True)
        for x, width, share, label in [(300, 150, power / powers[0], f"{power:.2f}"), (600, 180, power / total, f"{power / total * 100:.0f}%")]:
            b += rect(x, y, width * share, 22, BLUE, r=3)
            b += text(x + width * share + 10, y + 16, label, 14, weight=700 if label[-1] == "%" else 400)
    for x in (236, 540):
        b += line(x, 188, x + 36, 188, GREY, 1.5, 'marker-end="url(#a)"')
    b += line(300, 278, 500, 278) + line(600, 278, 840, 278)
    b += text(300, 302, f"total = {total:.2f}", 14, weight=600) + text(600, 302, "total = 100%", 14, weight=600)
    b += text(40, 340, "e is a fixed number, about 2.72. The order never changes, but the biggest score gets a much bigger share.", 14, GREY)
    save("softmax", 900, 364, "Softmax turns the scores 2, 1, 0 and -1 into 64, 24, 9 and 3 percent", b)


def mask():
    words = ["Once", "upon", "a", "time", "there", "was"]
    s, x0, y0 = 46, 170, 78
    b = text(x0, 36, "can look at", 14, GREY)
    total, outline = 7.5, ""
    for r, w in enumerate(words):
        b += text(x0 - 14, y0 + r * s + 28, w, 14, anchor="end", mono=True)
        b += text(x0 + r * s + 21, y0 - 12, w, 13, anchor="middle", mono=True)
        for c in range(6):
            b += rect(x0 + c * s, y0 + r * s, s - 4, s - 4, BLUE if c <= r else "#eeeeee", r=4)
        outline += during(r, r + 1 if r < 5 else total, total, rect(x0 - 5, y0 + r * s - 5, 6 * s + 6, s + 6, "none", INK, 8, 'stroke-width="2"'))
    b += outline
    for y, color, a, c in [(130, BLUE, "Allowed", "A past word, or the word itself."),
                           (190, "#eeeeee", "Blocked", "A future word. Looking would be cheating.")]:
        b += rect(500, y - 16, 22, 22, color, r=4) + text(534, y, a, 15, weight=600) + text(534, y + 22, c, 14, GREY)
    b += text(500, 262, "Read it row by row. “time” can see", 14) + text(500, 284, "“Once upon a time” and nothing after it.", 14)
    save("causal-mask", 900, 376, "Each word can only look at itself and the words before it", b)


def rotation():
    x, y, turn = 4, 1, math.radians(50)
    x2, y2 = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
    ox, oy, u, total = 90, 318, 56, 9
    X, Y = (lambda v: ox + v * u), (lambda v: oy - v * u)

    def fade(body, start):
        return (f'<g>{body}<animate attributeName="opacity" dur="{total}s" repeatCount="indefinite" '
                f'keyTimes="0;{start / total:.4f};{(start + 0.5) / total:.4f};0.97;1" values="0;0;1;1;0"/></g>')

    def hand(a, c, color):
        return (line(ox, oy, X(a), Y(c), color, 4, 'stroke-linecap="round"')
                + f'<circle cx="{n(X(a))}" cy="{n(Y(c))}" r="7" fill="{color}" stroke="#ffffff" stroke-width="2"/>')

    b = text(40, 36, "Rotating one pair of numbers", 16, weight=600)
    for v in range(1, 6):
        b += line(X(v), Y(0), X(v), Y(4.6), "#f0f0f0") + text(X(v), oy + 20, str(v), 13, GREY, "middle")
        if v < 5:
            b += line(X(0), Y(v), X(5.2), Y(v), "#f0f0f0") + text(ox - 12, Y(v) + 5, str(v), 13, GREY, "end")
    b += line(ox, oy, X(5.3), oy, "#9a9a9a", 1.5, 'marker-end="url(#a)"') + line(ox, oy, ox, Y(4.7), "#9a9a9a", 1.5, 'marker-end="url(#a)"')
    b += text(X(5.3) + 6, oy + 5, "x", 14, GREY) + text(ox - 14, Y(4.7) + 6, "y", 14, GREY, "end")
    b += hand(x, y, BLUE) + text(X(x) + 14, Y(y) + 5, "before (4, 1)", 14, weight=600)
    spin = (f'<animateTransform attributeName="transform" type="rotate" dur="{total}s" repeatCount="indefinite" calcMode="spline" '
            f'keySplines="0 0 1 1;0.4 0 0.2 1;0 0 1 1;0 0 1 1" keyTimes="0;0.12;0.36;0.97;1" '
            f'values="0 {ox} {oy};0 {ox} {oy};-50 {ox} {oy};-50 {ox} {oy};0 {ox} {oy}"/>')
    b += f'<g transform="rotate(-50 {ox} {oy})">{hand(x, y, ORANGE)}{spin}</g>'
    a0, r = math.atan2(y, x), 92
    start, end, mid = a0 + 0.06, a0 + turn - 0.08, a0 + turn / 2
    arc = (f"M{n(ox + r * math.cos(start))} {n(oy - r * math.sin(start))} "
           f"A{r} {r} 0 0 0 {n(ox + r * math.cos(end))} {n(oy - r * math.sin(end))}")
    b += fade(path(arc, GREY, 1.5, 'marker-end="url(#a)"') + text(ox + 60 * math.cos(mid), oy - 60 * math.sin(mid) + 5, "50°", 14, anchor="middle"), 2.2)
    after = line(X(x2), Y(y2) + 9, X(x2), oy, ORANGE, 1.2, 'stroke-dasharray="4 4"') + line(X(x2) - 9, Y(y2), ox, Y(y2), ORANGE, 1.2, 'stroke-dasharray="4 4"')
    b += fade(after + text(X(x2) + 14, Y(y2) - 2, f"after ({x2:.1f}, {y2:.1f})", 14, weight=600), 3.3)

    xx = 530
    b += text(xx, 84, "1. Take one pair of numbers", 15, weight=600) + text(xx, 108, "x = 4, y = 1", 15, mono=True)
    b += fade(text(xx, 150, "2. Pick the angle for this position", 15, weight=600) + text(xx, 174, "θ = 50°", 15, mono=True), 1)
    b += fade(text(xx, 216, "3. Put them into the formula", 15, weight=600)
              + text(xx, 242, "x' = 4 × cos(50°) - 1 × sin(50°)", 14, mono=True) + text(xx + 25, 264, f"= {x2:.1f}", 14, mono=True, weight=700)
              + text(xx, 292, "y' = 4 × sin(50°) + 1 × cos(50°)", 14, mono=True) + text(xx + 25, 314, f"= {y2:.1f}", 14, mono=True, weight=700), 3.3)
    b += text(40, 376, "The arrow points in a new direction, but its length stays the same. Only the angle carries the position.", 14, GREY)
    save("rotation", 900, 400, "The point (4, 1) is rotated by 50 degrees around the origin and becomes (1.8, 3.7)", b)


def rope():
    b = text(40, 38, "The same word at six different positions", 16, weight=600)
    total, r = 7.5, 34
    for row, (label, turn) in enumerate([("fast pair", 50), ("slow pair", 9)]):
        cy = 118 + row * 110
        b += text(40, cy + 5, label, 14, GREY)
        for p in range(6):
            cx, a = 190 + p * 120, math.radians(p * turn)
            b += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fafafa" stroke="{LINE}"/>'
            b += line(cx, cy, cx + (r - 4) * math.cos(a), cy - (r - 4) * math.sin(a), BLUE if row == 0 else ORANGE, 3, 'stroke-linecap="round"')
            b += f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{INK}"/>'
    for p in range(6):
        cx = 190 + p * 120
        b += text(cx, 292, f"position {p}", 13, GREY, "middle")
        b += during(p, p + 1 if p < 5 else total, total, rect(cx - 48, 72, 96, 232, "none", INK, 12, 'stroke-width="2"'))
    b += text(40, 334, "The turn between two words depends only on how far apart they are, not on where the sentence starts.", 14, GREY)
    save("rope", 900, 356, "Rotary position embeddings turn each pair of numbers by an angle that depends on position", b)


def rope_distance():
    turn, places, step = 50, [0, 1, 3, 5], 3.2                 # degrees per position, where the pair of words stands
    total, score = step * len(places), math.cos(math.radians(50))
    x0, slot, cx, cy, r = 40, 102.5, 170, 276, 92
    words = [("little", BLUE), ("girl", ORANGE)]

    def glide(kind, values):                                   # wait in each place, then move smoothly to the next one
        keys, vals = [], []
        for k, v in enumerate(values):
            keys += [k * step / total, ((k + 1) * step - 0.9) / total]
            vals += [v, v]
        keys, vals = keys + [1], vals + [values[0]]
        splines = ";".join(["0 0 1 1", "0.4 0 0.2 1"] * len(values))
        return (f'<animateTransform attributeName="transform" type="{kind}" dur="{total}s" repeatCount="indefinite" '
                f'calcMode="spline" keySplines="{splines}" keyTimes="{";".join(f"{t:.4f}" for t in keys)}" values="{";".join(vals)}"/>')

    b = text(40, 36, "The same two words at different places in the text", 16, weight=600)
    for q in range(8):
        b += rect(x0 + q * slot, 58, slot - 8, 40, "#f6f6f6", LINE, 8) + text(x0 + q * slot + slot / 2 - 4, 120, f"position {q}", 13, GREY, "middle")
    pair = "".join(chip(x0 + k * slot + 3, 61, w, color, slot - 14, 34)[0] for k, (w, color) in enumerate(words))
    b += f'<g>{pair}{glide("translate", [f"{n(p * slot)} 0" for p in places])}</g>'

    b += f'<circle cx="{cx}" cy="{cy}" r="{r + 12}" fill="#fafafa" stroke="{LINE}"/>'
    ex, ey = cx + r * math.cos(math.radians(turn)), cy - r * math.sin(math.radians(turn))
    wedge = path(f"M{cx} {cy} L{cx + 46} {cy} A46 46 0 0 0 {n(cx + 46 * math.cos(math.radians(turn)))} {n(cy - 46 * math.sin(math.radians(turn)))} Z", "none", 0, fill=TINT[YELLOW])
    hands = "".join(line(cx, cy, x, y, color, 4, 'stroke-linecap="round"') + f'<circle cx="{n(x)}" cy="{n(y)}" r="7" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
                    for x, y, color in [(cx + r, cy, BLUE), (ex, ey, ORANGE)])
    b += f'<g>{wedge}{hands}{glide("rotate", [f"{-p * turn} {cx} {cy}" for p in places])}</g>'

    xx = 340
    b += text(xx, 208, "both hands turn", 14, GREY) + text(xx, 322, "these never change", 14, GREY)
    for k, (w, color) in enumerate(words):
        y = 238 + k * 30
        b += f'<circle cx="{xx + 7}" cy="{y - 5}" r="6" fill="{color}"/>' + text(xx + 22, y, w, 15, mono=True)
        for j, p in enumerate(places):
            value = text(xx + 100, y, f"position {p + k}, turned by {(p + k) * turn}°", 15)
            b += during(j * step, (j + 1) * step, total, value, 1 if j == 0 else 0)
    b += rect(xx, 336, 520, 42, TINT[YELLOW], YELLOW, 8)
    b += text(xx + 18, 362, f"angle between them: {turn}°", 15, weight=600) + text(xx + 290, 362, f"score: cos({turn}°) = {score:.2f}", 15, weight=600)
    b += text(40, 428, "This uses the fast pair, which turns 50° per position. Both hands start in the same direction, with a length of 1.", 14, GREY)
    save("rope-distance", 900, 450, "Two neighbouring words move along the text, both hands turn by the same amount, and the angle and score between them stay the same", b)


def block():
    cy, b = 170, text(40, 38, "One transformer block", 16, weight=600)
    boxes = [(120, 90, "Norm", "keep sizes sane", "#999999"), (240, 130, "Attention", "words talk", BLUE),
             (500, 90, "Norm", "keep sizes sane", "#999999"), (620, 130, "Feed forward", "each word thinks", ORANGE)]
    b += line(40, cy, 862, cy, GREY, 2, 'marker-end="url(#a)"')
    for x0, x1 in [(84, 426), (464, 806)]:
        b += path(f"M{x0} {cy} V90 H{x1} V{cy - 18}", AQUA, 2.5, 'marker-end="url(#a)"')
        b += text((x0 + x1) / 2, 80, "shortcut: keep the original", 13, GREY, "middle")
    for x, w, a, c, color in boxes:
        b += rect(x, cy - 32, w, 64, TINT[color], color) + text(x + w / 2, cy + 5, a, 15, anchor="middle", weight=600)
        b += text(x + w / 2, cy + 54, c, 13, GREY, "middle")
    for x in (426, 806):
        b += f'<circle cx="{x}" cy="{cy}" r="16" fill="#ffffff" stroke="{AQUA}" stroke-width="2.5"/>' + text(x, cy + 7, "+", 22, anchor="middle")
    main = f"M40 {cy} H860"
    side = f"M40 {cy} H84 V90 H426 V{cy} H464 V90 H806 V{cy} H860"
    for d, color in [(main, BLUE), (side, AQUA)]:
        b += f'<circle r="7" fill="{color}"><animateMotion dur="5s" repeatCount="indefinite" path="{d}"/></circle>'
    b += text(40, 262, "The input goes through the boxes, and a copy of it travels on the shortcut. At each + the two are added.", 14, GREY)
    save("block", 900, 286, "Data flow through one transformer block with two shortcuts", b)


def training_loop():
    w, h, arrow = 236, 104, 'marker-end="url(#a)"'
    boxes = [("Get a batch", "pick 16 pieces of text", "get_batch(...)", "#999999", 36, 36),
             ("1. Guess", "predict the next tokens", "model(x, y)", BLUE, 332, 36),
             ("2. Measure", "how wrong was it?", "loss", ORANGE, 628, 36),
             ("3. Blame", "find the gradients", "loss.backward()", YELLOW, 628, 224),
             ("4. Nudge", "change the weights a little", "optimizer.step()", AQUA, 332, 224)]
    b = ""
    for title, what, code, color, x, y in boxes:
        b += rect(x, y, w, h, TINT[color], color, 12, 'stroke-width="2"') + text(x + w / 2, y + 32, title, 20, anchor="middle", weight=600)
        b += text(x + w / 2, y + 58, what, 16, anchor="middle") + text(x + w / 2, y + 86, code, 15, GREY, "middle", mono=True)
    b += line(278, 88, 324, 88, GREY, 2.5, arrow) + line(574, 88, 620, 88, GREY, 2.5, arrow)
    b += line(746, 146, 746, 216, GREY, 2.5, arrow) + line(622, 276, 576, 276, GREY, 2.5, arrow)
    b += path("M326 276 H154 V148", GREY, 2.5, arrow)
    b += text(166, 206, "repeat 1,600 times", 17, weight=600)
    save("training-loop", 900, 364, "The training loop: get a batch, guess, measure, blame, nudge, and repeat", b)


def logloss():
    f = Frame(900, 330, (0, 1), (0, 5), "probability given to the correct token", "loss")
    pts = [(p / 200, -math.log(p / 200)) for p in range(2, 201) if -math.log(p / 200) <= 5]
    f.line(pts, BLUE)
    for p, label in [(0.02, "2% sure: loss 3.9"), (0.2, "20% sure: loss 1.6"), (0.9, "90% sure: loss 0.1")]:
        f.dot(p, -math.log(p), BLUE)
        end = p > 0.8
        f.b += text(f.x(p) + (4 if end else 12), f.y(-math.log(p)) - (12 if end else 8), label, 14, anchor="end" if end else "start")
    f.save("loss-function", "Loss is high when the model gives the correct token a low probability")


def silu_curve():
    def silu(v):
        return v / (1 + math.exp(-v))

    f = Frame(900, 370, (-6, 4), (-1, 4), "number going in", "number coming out", 40, 10, 5)
    f.b += line(f.x(-6), f.y(0), f.x(4), f.y(0), "#9a9a9a", 1.5) + line(f.x(0), f.y(-1), f.x(0), f.y(4), "#9a9a9a", 1.5)
    f.line([(0, 0), (4, 4)], "#b5b5b5", "5 6")
    f.line([(i / 20, silu(i / 20)) for i in range(-120, 81)], BLUE)
    for v, dx, dy, anchor, label in [(3, 14, 20, "start", "mostly kept"), (-1, 0, 32, "middle", "a small negative number"), (-5, 0, -16, "middle", "almost nothing left")]:
        f.dot(v, silu(v), BLUE)
        f.b += text(f.x(v) + dx, f.y(silu(v)) + dy, f"{v} → {silu(v):.2f}", 14, anchor=anchor, weight=600)
        side = 46 if anchor == "middle" else 0
        if anchor == "start":
            f.b += text(f.x(v) + dx, f.y(silu(v)) + dy + 19, label, 13, GREY)
        elif v == -5:
            f.b += text(f.x(v), f.y(silu(v)) + dy - 19, label, 13, GREY, "middle")
        else:
            f.b += text(f.x(v) + side, f.y(silu(v)) + dy, label, 13, GREY)
    f.b += text(f.x(2.35), f.y(2.62), "dashed: if nothing changed", 13, GREY, "end")
    f.save("silu", "The SiLU curve lets positive numbers through and pushes negative numbers towards zero")


def descent():
    b = ""
    panels = [("Too small", "safe, but very slow", 0.02), ("Just right", "quick and steady", 0.2), ("Too big", "jumps out of the valley", 1.06)]
    for k, (a, c, lr) in enumerate(panels):
        x0 = 30 + k * 290
        X = lambda v: x0 + 130 + v * 62
        Y = lambda v: 250 - v * v * 45
        curve = "M" + " L".join(f"{n(X(v / 20))} {n(Y(v / 20))}" for v in range(-40, 41))
        b += text(x0 + 130, 38, a, 16, anchor="middle", weight=600) + text(x0 + 130, 60, c, 14, GREY, "middle")
        b += path(curve, "#bdbdbd", 3)
        v, vs = -1.3, []
        for _ in range(9):
            vs.append(v)
            v -= lr * 2 * v
        vs = [max(-1.98, min(1.98, v)) for v in vs]
        color = [BLUE, AQUA, ORANGE][k]
        for v in vs[:-1]:
            b += f'<circle cx="{n(X(v))}" cy="{n(Y(v) - 8)}" r="3.5" fill="{color}" opacity="0.4"/>'
        keys = ";".join(f"{i / len(vs):.3f}" for i in range(len(vs)))
        anim = "".join(f'<animate attributeName="{attr}" dur="7s" repeatCount="indefinite" calcMode="discrete" keyTimes="{keys}" '
                       f'values="{";".join(n(fn(v)) for v in vs)}"/>' for attr, fn in [("cx", X), ("cy", lambda v: Y(v) - 8)])
        b += f'<circle cx="{n(X(vs[-1]))}" cy="{n(Y(vs[-1]) - 8)}" r="9" fill="{color}">{anim}</circle>'
        b += text(x0 + 130, 284, "lowest loss", 13, GREY, "middle")
    save("learning-rate", 900, 304, "A ball rolling into a valley with a small, a good and a large learning rate", b)


def model_stages():
    # the two answers are real: src/generate.py with the base and the chat model, temperature 0.7, seed 2
    w, h, top = 236, 232, 92
    cards = [("Base model", "continues text", ["“I've been in a cruel", "voice, and I'm sure I", "should be very little", "about it ...”"], BLUE, 24),
             ("Fine-tuned model", "follows requests", ["“And what have you", "done with our books?”"], AQUA, 332),
             ("Preference-tuned", "gives the answers", None, "#999999", 640)]
    b = text(24, 40, "What each model does with “Ask me a question.”", 19, weight=600)
    for title, does, answer, color, x in cards:
        dash = "" if answer else 'stroke-dasharray="7 6"'
        b += rect(x, top, w, h, TINT[color], color, 12, f'stroke-width="2" {dash}')
        b += text(x + w / 2, top + 36, title, 20, anchor="middle", weight=600) + text(x + w / 2, top + 62, does, 17, anchor="middle")
        if answer:
            b += line(x + 20, top + 82, x + w - 20, top + 82, color, 1)
            for k, s in enumerate(answer):
                b += text(x + w / 2, top + 114 + k * 26, s, 16, anchor="middle")
        else:
            b += text(x + w / 2, top + 84, "people prefer", 17, anchor="middle")
            b += text(x + w / 2, top + 148, "not trained", 16, GREY, "middle") + text(x + w / 2, top + 172, "in this post", 16, GREY, "middle")
    for x in (264, 572):
        b += line(x, top + h / 2, x + 62, top + h / 2, GREY, 2.5, 'marker-end="url(#a)"')
    b += text(296, 356, "trained on request and answer pairs", 16, GREY, "middle") + text(604, 356, "trained on which answer is better", 16, GREY, "middle")
    for x in (296, 604):
        b += line(x, 338, x, top + h / 2 + 10, "#b5b5b5", 1.5, 'stroke-dasharray="3 4"')
    save("model-stages", 900, 378, "A base model continues text, a fine-tuned model follows requests, and a preference-tuned model gives the answers people prefer", b)


def sft_mask(tok):
    rows = [("<|user|>", 0), ("Ask me a question.", 0), ("<|assistant|>", 0)]
    b = text(40, 40, "One training example", 16, weight=600)
    x = 40
    for s, _ in rows:
        c, w = chip(x, 60, s, "#999999", size=13)
        b += c
        x += w + 6
    c, w1 = chip(40, 118, "Where did the little fox go?", AQUA, size=13)
    d, w2 = chip(46 + w1, 118, "<|end|>", AQUA, size=13)
    b += c + d
    b += text(x + 12, 82, "read, but not graded", 14, GREY) + text(58 + w1 + w2, 140, "graded: the model learns to write this", 14, GREY)
    b += text(40, 190, "The question gets the target -100, so it adds nothing to the loss. Only the answer teaches the model.", 14, GREY)
    save("sft-mask", 900, 214, "Only the answer part of an instruction example is graded", b)


def top_p():
    limit = 95
    cases = [(40, "The model is sure", "Once upon a ...", [("time", 81), ("day", 15), ("hill", 1), ("moment", 1), ("tree", 1), ("word", 1)]),
             (480, "The model is not sure", "She saw a ...", [("man", 30), ("little", 25), ("bird", 20), ("door", 13), ("light", 8), ("king", 4)])]
    b = text(40, 36, "Top-p = 0.95: keep adding tokens until the total reaches 95%", 16, weight=600)
    for x, title, prompt, tokens in cases:
        assert sum(v for _, v in tokens) == 100
        b += text(x, 74, title, 15, weight=600) + text(x, 95, prompt, 14, GREY, mono=True)
        b += text(x + 380, 95, "running total", 13, GREY, "end")
        total, kept = 0, 0
        for k, (word, value) in enumerate(tokens):
            y, keep = 110 + k * 34, total < limit
            total += value
            kept += keep
            ink = INK if keep else "#a5a5a5"
            b += text(x + 62, y + 17, word, 14, ink, "end", mono=True)
            b += rect(x + 72, y, max(3, value * 2), 24, BLUE if keep else "#dcdcdc", r=3)
            b += text(x + 72 + max(3, value * 2) + 8, y + 17, f"{value}%", 14, ink)
            b += text(x + 380, y + 17, f"{total}%", 14, ink, "end", 700 if keep and total >= limit else 400)
        y = 110 + kept * 34 - 5
        b += line(x, y, x + 380, y, ORANGE, 2, 'stroke-dasharray="6 5"')
        b += text(x, 344, f"{kept} tokens stay, {len(tokens) - kept} dropped" if kept > 1 else "", 15, weight=600)
    b += text(40, 378, "The model then picks one of the blue tokens. The numbers are made up for this example.", 14, GREY)
    save("top-p", 900, 402, "With top-p at 95%, a sure model keeps 2 tokens and an unsure model keeps 5", b)


def kv_cache():
    words, s, b = ["Once", "upon", "a", "time", "there", "was"], 40, ""
    total = 8
    for k, (a, c) in enumerate([("Without a cache", "every step does all the old work again"), ("With a cache", "every step only does the new token")]):
        x0 = 100 + k * 430
        b += text(x0, 38, a, 16, weight=600) + text(x0, 60, c, 14, GREY)
        for r in range(6):
            row = text(x0 - 12, 82 + r * s + 23, f"{r + 1}", 13, GREY, "end")
            for q in range(r + 1):
                new = k == 0 or q == r
                row += rect(x0 + q * s, 82 + r * s, s - 4, s - 4, ORANGE if new else TINT[BLUE], "none" if new else BLUE, 4)
            b += during(0.5 + r, total, total, row, rest=1)
    b += text(40, 105, "step", 13, GREY)
    for x, f, st, l in [(100, ORANGE, "none", "worked out in this step"), (330, TINT[BLUE], BLUE, "already saved, just read it")]:
        b += rect(x, 336, 18, 18, f, st, 4) + text(x + 26, 350, l, 14)
    save("kv-cache", 900, 374, "A cache avoids repeating work for old tokens", b)


# ---------------------------------------------------------------- charts

class Frame:
    def __init__(self, w, h, xr, yr, xlabel, ylabel, right=40, xt=5, yt=5, xfmt=None, top=46):
        self.w, self.h, self.xr, self.yr = w, h, xr, yr
        self.l, self.r, self.t, self.bot = 70, right, top, 58
        self.b = text(24, 28, ylabel, 14, GREY)
        xfmt = xfmt or (lambda v: f"{v:g}" if v < 1000 else f"{v:,.0f}")
        for i in range(yt + 1):
            v = yr[0] + (yr[1] - yr[0]) * i / yt
            self.b += line(self.l, self.y(v), w - self.r, self.y(v)) + text(self.l - 10, self.y(v) + 5, f"{v:g}", 13, GREY, "end")
        for i in range(xt + 1):
            v = xr[0] + (xr[1] - xr[0]) * i / xt
            self.b += text(self.x(v), h - self.bot + 22, xfmt(v), 13, GREY, "middle")
        self.b += text((self.l + w - self.r) / 2, h - 14, xlabel, 14, GREY, "middle")

    def x(self, v):
        return self.l + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * (self.w - self.l - self.r)

    def y(self, v):
        return self.h - self.bot - (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * (self.h - self.t - self.bot)

    def line(self, pts, color, dash=""):
        d = "M" + " L".join(f"{n(self.x(a))} {n(self.y(b))}" for a, b in pts)
        self.b += path(d, color, 2.5, f'stroke-dasharray="{dash}"' if dash else "")

    def dot(self, a, b, color):
        self.b += f'<circle cx="{n(self.x(a))}" cy="{n(self.y(b))}" r="5" fill="{color}" stroke="#ffffff" stroke-width="2"/>'

    def end_label(self, a, b, color, s, dy=5):
        self.b += f'<circle cx="{n(self.x(a) + 14)}" cy="{n(self.y(b) + dy - 5)}" r="5" fill="{color}"/>'
        self.b += text(self.x(a) + 25, self.y(b) + dy, s, 14)

    def save(self, name, title):
        save(name, self.w, self.h, title, self.b)


def read(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def lr_compare():
    f = Frame(900, 360, (0, 300), (4, 8), "training step", "validation loss (lower is better)", 190, 6, 4)
    for name, color, label in [("lr_0.00003", BLUE, "too small (0.00003)"), ("lr_0.003", AQUA, "good (0.003)"), ("lr_0.3", ORANGE, "too big (0.3)")]:
        pts = [(e[0], min(e[2], 8)) for e in read(name)["evals"]]
        f.line(pts, color)
        f.end_label(*pts[-1], color, label)
    f.save("learning-rate-runs", "Validation loss for three learning rates on a small model")


def schedule():
    log = read("base")
    last = log["steps"][-1][0] + 1
    f = Frame(900, 290, (0, last), (0, 1), "training step", "learning rate (× 0.001)", 40, 4, 4)
    f.line([(s[0], s[2] * 1000) for s in log["steps"]], BLUE)
    f.b += text(f.x(last * 0.45), f.y(0.8), "a short warm up, then slower and slower", 14)
    f.save("lr-schedule", "The learning rate rises for a short time and then falls slowly")


def loss_curve():
    log, ev = read("base"), read("eval")["loss"]
    last = log["evals"][-1][0]
    f = Frame(900, 420, (0, last), (3, 8), "training step", "loss (lower is better)", 170, 4, 5)
    f.line([(e[0], e[1]) for e in log["evals"]], BLUE)
    f.line([(e[0], e[2]) for e in log["evals"]], ORANGE)
    t, v = log["evals"][-1][1:3]
    f.end_label(last, v, ORANGE, "validation", 0)
    f.end_label(last, t, BLUE, "training", 12)
    for key, label in [("random guess", "random guessing"), ("single token counts", "counting single tokens"), ("pair counts", "counting pairs")]:
        f.b += line(f.x(0), f.y(ev[key]), f.x(last), f.y(ev[key]), "#8a8a8a", 1.5, 'stroke-dasharray="5 5"')
        f.b += text(f.x(last) - 6, f.y(ev[key]) - 8, f"{label} ({ev[key]:.2f})", 13, GREY, "end")
    f.save("loss-curve", "Training and validation loss of the model, with simple baselines")


def overfit():
    log = read("overfit")["evals"]
    last = log[-1][0]
    top = math.ceil(max(e[2] for e in log))
    f = Frame(900, 380, (0, last), (0, top), "training step", "loss (lower is better)", 150, 4, top)
    f.line([(e[0], e[1]) for e in log], BLUE)
    f.line([(e[0], e[2]) for e in log], ORANGE)
    f.end_label(last, log[-1][1], BLUE, "training")
    f.end_label(last, log[-1][2], ORANGE, "validation")
    best = min(log, key=lambda e: e[2])
    f.dot(best[0], best[2], ORANGE)
    f.b += text(f.x(best[0]) + 4, f.y(best[2]) + 24, f"best point: stop here (step {best[0]})", 14)
    f.save("overfitting", "Validation loss gets worse while training loss keeps falling")


def sft_result():
    r = read("eval")["instructions"]
    b = text(40, 38, "Did the answer match the request? 25 requests of each kind, in wordings the model never saw", 16, weight=600)
    y = 66
    for kind in ["question", "shout", "dialogue", "statement"]:
        b += text(40, y + 31, kind, 15)
        for m, color, name in [("base", "#999999", "base model"), ("chat", BLUE, "fine tuned")]:
            v = sum(ok for _, check, _, ok in r[m]["samples"] if check == kind)
            b += text(236, y + 17, name, 14, GREY, "end") + rect(250, y, max(3, v * 22), 22, color, r=4)
            b += text(250 + max(3, v * 22) + 10, y + 17, f"{v} of 25", 14)
            y += 26
        y += 16
    save("sft-results", 900, y + 6, "The fine tuned model follows most requests, the base model almost none", b)


# ---------------------------------------------------------------- pictures that need the trained model

def vectors(tok, model):
    """One token vector times three weight matrices, with real numbers from the first attention layer."""
    layer, dim = model.blocks[0], model.cfg.dim
    matrices = [m.T.detach() for m in layer.attention.qkv.weight.chunk(3, dim=0)]        # (256 in, 256 out)
    kinds = [("query", ORANGE), ("key", BLUE), ("value", AQUA)]
    shown = list(range(5)) + [None, dim - 1]                   # five numbers, "...", and the last one
    step, words = 4.5, ["little", "ran", "it"]
    total = step * len(words)

    def strip(x, y, c, values, color):
        big, b = values.abs().max().item() * 0.5, ""
        for k, q in enumerate(shown):
            if q is None:
                b += text(x + k * c + c / 2 - 1.5, y + c / 2 + 2, "...", 15, GREY, "middle", 700)
            else:
                shade = 0.12 + 0.88 * min(1, abs(values[q].item()) / big)
                b += rect(x + k * c, y, c - 3, c - 3, color, color, 4, f'fill-opacity="{n(shade)}"')
        return b

    def width(x, y, w, s):
        arrow = 'marker-start="url(#a)" marker-end="url(#a)"'
        return line(x, y, x + w, y, GREY, 1.2, arrow) + text(x + w / 2, y + 18, s, 13, GREY, "middle")

    xt, ct, xm, cm, xo, rows = 40, 27, 366, 13, 660, [96, 232, 368]
    middle = rows[1] + 45
    b = ""
    for x, a, c in [(xt, "1 vector", "one row of numbers"), (xm - 26, "3 weight matrices", "full tables, the same for every token"),
                    (xo, "3 new vectors", "different for every token")]:
        b += text(x, 34, a, 16, weight=600) + text(x, 54, c, 13, GREY)
    b += width(xt, middle + 28, 7 * ct - 3, f"{dim} numbers")
    for (name, color), m, y in zip(kinds, matrices, rows):
        b += line(xt + 7 * ct + 8, middle, xm - 44, y + 45, GREY, 1.5, 'marker-end="url(#a)"')
        b += text(xm - 24, y + 52, "×", 20, anchor="middle")
        big = m.abs().max().item() * 0.3
        for r, i in enumerate(shown):
            for k, j in enumerate(shown):
                if i is None or j is None:
                    if (i is None and k in (0, 2, 4, 6)) or (j is None and r in (0, 2, 4, 6)):
                        b += f'<circle cx="{xm + k * cm + 5.5}" cy="{y + r * cm + 5.5}" r="1.4" fill="{GREY}"/>'
                else:
                    shade = 0.12 + 0.88 * min(1, abs(m[i, j].item()) / big)
                    b += rect(xm + k * cm, y + r * cm, cm - 2, cm - 2, "#555555", r=2, extra=f'fill-opacity="{n(shade)}"')
        b += rect(xm - 5, y - 5, 7 * cm + 8, 7 * cm + 8, "none", color, 6, 'stroke-width="2"')
        b += text(xm + 100, y + 32, f"{name} weight", 14, weight=600) + text(xm + 100, y + 50, "matrix", 14, weight=600)
        b += text(xm + 100, y + 70, f"{dim} × {dim}", 13, GREY)
        b += text(xo - 34, y + 52, "=", 20, anchor="middle") + text(xo, y + 20, f"{name} vector", 14, weight=600)
        b += width(xo, y + 66, 7 * ct - 3, f"{dim} numbers")
    for w, word in enumerate(words):
        vector = model.embed.weight[tok.encode(" " + word)[0]].detach()
        normal = layer.norm1(vector).detach()
        start, rest = w * step, 1 if w == len(words) - 1 else 0
        g = text(xt, middle - 56, "token", 14, GREY) + chip(xt + 48, middle - 75, word, YELLOW, h=28)[0]
        b += during(start, start + step, total, g + strip(xt, middle - 13, ct, vector, YELLOW), rest)
        for k, ((name, color), m, y) in enumerate(zip(kinds, matrices, rows)):
            b += during(start + 0.8 + k * 0.5, start + step, total, strip(xo, y + 32, ct, normal @ m, color), rest)
    b += text(40, 500, "Watch the token change: the vectors get new numbers every time, while the three matrices never change.", 14, GREY)
    save("vectors", 900, 522, "One token vector of 256 numbers is multiplied by three weight matrices of 256 by 256 to give a query, a key and a value vector", b)


def feed_forward(tok, model):
    """Stretch, gate, squeeze, with the real numbers of the last token of "The little girl" in block 1."""
    import torch
    import torch.nn.functional as F
    ids = tok.encode("The little girl")
    layer, count = model.blocks[0], len(ids)
    with torch.no_grad():
        x = model.embed(torch.tensor([ids]))
        x = x + layer.attention(layer.norm1(x), model.cos[:count], model.sin[:count])
        x = layer.norm2(x)[0, -1]
        up, gate = layer.feed_forward.up(x), F.silu(layer.feed_forward.gate(x))
        mixed = up * gate
        out = layer.feed_forward.down(mixed)

    def tidy(q):                                               # the rounded numbers should multiply correctly
        return f"{round(up[q].item(), 2) * round(gate[q].item(), 2):.2f}" == f"{mixed[q].item():.2f}"

    hidden, some = len(up), 16
    for first in range(hidden - some):                         # find 16 neighbours with one clear "open" and one clear "closed"
        near = range(first, first + some)
        opened = [q for q in near if up[q] > 0.6 and gate[q] > 0.5 and tidy(q)]
        closed = [q for q in near if up[q] > 0.6 and 0 < gate[q] < 0.08 and tidy(q)]
        if opened and closed and abs(opened[0] - closed[0]) > 3:
            break
    opened, closed, c = opened[0], closed[0], 15

    def strip(x0, y, values, places, size, color, biggest):
        b = ""
        for k, q in enumerate(places):
            if q is None:
                b += text(x0 + k * size + size / 2 - 1, y + size / 2 + 2, "...", 13, GREY, "middle", 700)
            else:
                shade = 0.06 + 0.94 * min(1, abs(values[q].item()) / biggest)
                b += rect(x0 + k * size, y, size - 2, size + 4, color, color, 3, f'fill-opacity="{n(shade)}"')
        return b

    arrow = 'marker-end="url(#a)"'
    small, wide = [0, 1, 2, 3, 4, None, len(x) - 1], list(range(first, first + some)) + [None, hidden - 1]
    w, mid = len(wide) * c, 320
    left, right, centre, narrow = 30, 340, mid - w / 2, mid - 7 * 20 / 2
    marks = [(opened, "a"), (closed, "b")]

    def tags(x0, y):
        return "".join(text(x0 + (q - first) * c + 6.5, y, name, 13, anchor="middle", weight=700) for q, name in marks)

    b = text(30, 34, "What happens to one token in the feed forward network", 16, weight=600)
    b += strip(narrow, 66, x, small, 20, YELLOW, x.abs().max().item() * 0.5) + text(narrow - 14, 83, "256 numbers", 14, anchor="end")
    b += (line(mid - 30, 100, left + w / 2, 138, GREY, 1.5, arrow) + line(mid + 30, 100, right + w / 2, 138, GREY, 1.5, arrow)
              + text(left, 160, "up", 14, weight=600) + text(left + w, 160, f"{hidden} numbers", 13, GREY, "end")
              + strip(left, 172, up, wide, c, BLUE, 1.2) + tags(left, 208)
              + text(right, 160, "gate, after SiLU", 14, weight=600) + text(right + w, 160, f"{hidden} numbers", 13, GREY, "end")
              + strip(right, 172, gate, wide, c, ORANGE, 1.0) + tags(right, 208))
    b += (text(mid, 188, "×", 20, anchor="middle") + line(mid, 214, mid, 248, GREY, 1.5, arrow)
              + strip(centre, 260, mixed, wide, c, AQUA, 1.0) + tags(centre, 296)
              + text(centre - 12, 274, f"{hidden} numbers", 14, anchor="end"))
    b += (line(mid, 304, mid, 338, GREY, 1.5, arrow) + strip(narrow, 350, out, small, 20, YELLOW, out.abs().max().item() * 0.5)
              + text(narrow - 14, 367, "256 numbers", 14, anchor="end"))
    steps = [("1. Stretch", 152, ["256 numbers become 704, twice."]),
             ("2. Open or close", 222, ["The gate decides how much of", "each number gets through:",
                                              f"a: {up[opened].item():.2f} × {gate[opened].item():.2f} = {mixed[opened].item():.2f} half open",
                                              f"b: {up[closed].item():.2f} × {gate[closed].item():.2f} = {mixed[closed].item():.2f} closed"]),
             ("3. Squeeze", 350, ["Back to 256 numbers."])]
    for title, y, lines in steps:
        b += text(650, y, title, 15, weight=600)
        for k, s in enumerate(lines):
            numbers = s[:2] in ("a:", "b:")
            b += text(650, y + 22 + k * 21, s, 12 if numbers else 14, INK if numbers else GREY, mono=numbers)
    b += text(30, 414, "Darker means a bigger number. Real values from block 1, with only some of the numbers drawn.", 14, GREY)
    save("feed-forward", 900, 438, "One token's 256 numbers are stretched to 704, multiplied by a gate, and squeezed back to 256", b)


def weight_tying(tok, model):
    """The embedding table is used twice: one row goes in, and every row is compared at the end."""
    import torch
    prompt, words = "She opened the", [" the", " said", " time", " door", " room", " window"]
    table, dim = model.embed.weight.detach(), model.cfg.dim
    ids = tok.encode(prompt)
    rows = sorted(tok.encode(w)[0] for w in words)
    final = []
    hook = model.norm.register_forward_hook(lambda module, given, result: final.append(result.detach()[0, -1]))
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0][0, -1]
    hook.remove()
    final, used, best = final[0], ids[-1], logits.argmax().item()
    assert best in rows and torch.allclose(table @ final, logits, atol=1e-4)
    shown = [0, 1, 2, 3, 4, 5, None, dim - 1]
    x0, y0, c, rh, right = 330, 104, 26, 34, 330 + 8 * 26
    arrow = 'marker-end="url(#a)"'

    def cells(x, y, values, colors, size, strength=1.0):
        big, b = values.abs().max().item() * 0.5, ""
        for k, q in enumerate(shown):
            if q is None:
                b += text(x + k * size + size / 2 - 1, y + size / 2 + 1, "...", 14, GREY, "middle", 700)
            else:
                v = values[q].item()
                b += rect(x + k * size, y, size - 3, size - 3, colors[0] if v > 0 else colors[1], r=3,
                          extra=f'fill-opacity="{n((0.12 + 0.8 * min(1, abs(v) / big)) * strength)}"')
        return b

    b = text(x0 + 4 * c, 34, "One shared table", 16, anchor="middle", weight=600)
    b += text(x0 + 4 * c, 56, f"{tok.vocab_size:,} rows × {dim} numbers", 14, GREY, "middle")
    b += rect(x0 - 92, y0 - 24, 8 * c + 102, len(rows) * rh + 36, "#fafafa", LINE, 10)
    top = max(logits[i].item() for i in rows)
    zero = right + 82
    for r, i in enumerate(rows):
        y, strong = y0 + r * rh, i in (used, best)
        b += text(x0 - 12, y + 17, show(tok, i), 14, anchor="end", mono=True, weight=700 if strong else 400)
        b += cells(x0, y, table[i], (BLUE, ORANGE), c, 1 if strong else 0.55)
        if i == used:
            b += rect(x0 - 5, y - 5, 8 * c + 7, c + 7, "none", YELLOW, 6, 'stroke-width="3"')
            row = y
        v = logits[i].item()
        w = abs(v) / top * 170
        b += line(right + 16, y + 12, zero - 36, y + 12, GREY, 1.2, arrow)
        b += rect(zero if v > 0 else zero - w, y + 1, max(2, w), 22, AQUA if i == best else "#b9b9b9", r=3)
        b += text(zero + max(w, 0) * (v > 0) + 10, y + 18, f"{v:.1f}", 14, weight=700 if i == best else 400)
    b += text(x0 - 40, y0 + len(rows) * rh + 4, "...", 15, GREY, "middle", 700)

    b += text(30, 34, "1. At the start", 15, weight=600) + text(30, 55, "look up one row", 14, GREY)
    b += chip(30, row - 1, show(tok, used), YELLOW, 70, 28, 14)[0] + line(106, row + 13, x0 - 100, row + 13, GREY, 1.5, arrow)
    b += text(zero, 34, "2. At the end", 15, weight=600) + text(zero, 55, "compare with every row", 14, GREY)

    yb = 392
    b += path(f"M{x0 - 100} {row + 30} H140 V{yb - 14}", GREY, 1.5, arrow) + text(152, 250, "copy", 13, GREY)
    b += cells(40, yb, table[used], (YELLOW, YELLOW), c) + text(40, yb + 44, f"the row of “{tok.decode([used]).strip()}”", 14, GREY)
    b += line(252, yb + 12, 318, yb + 12, GREY, 1.5, arrow)
    b += rect(328, yb - 12, 212, 48, "#f4f4f4", "#b5b5b5", 8) + text(434, yb + 17, "6 transformer blocks", 15, anchor="middle", weight=600)
    b += line(546, yb + 12, 620, yb + 12, GREY, 1.5, arrow)
    b += cells(632, yb, final, (AQUA, AQUA), c) + text(632, yb + 44, "the final vector", 14, GREY)
    b += line(734, yb - 8, 734, y0 + len(rows) * rh + 22, GREY, 1.5, arrow)
    b += text(746, yb - 22, "dot product", 13, GREY)
    b += text(30, 474, f"The text is “{prompt}”. The row that matches best is “{tok.decode([best]).strip()}”, so it gets the highest score. These are real scores.", 14, GREY)
    save("weight-tying", 900, 498, "The same table is used to look up the first vector and to score every token at the end", b)


def guessers(tok, model):
    """The top guess of each method after "He shook his", counted from the training text or taken from the model."""
    import numpy as np
    import torch
    words = ["He", "shook", "his"]
    ids = tok.encode(" ".join(words))
    data = np.fromfile("data/train.bin", dtype=np.uint16)
    common = tok.decode([np.bincount(data).argmax()])
    pair = tok.decode([np.bincount(data[1:][data[:-1] == ids[-1]]).argmax()]).strip()
    with torch.no_grad():
        ours = tok.decode([model(torch.tensor([ids]))[0][0, -1].argmax().item()]).strip()
    rows = [("Random guessing", 0, "any token", "all are equally likely", "#999999"),
            ("Counting tokens", 0, "a comma" if common == "," else common, "the most common token", "#999999"),
            ("Counting pairs", 1, pair, "often comes after “his”", YELLOW),
            ("Our model", 3, ours, "fits the whole text", BLUE)]
    b = text(30, 38, "What comes after “He shook his”?", 17, weight=600)
    b += text(230, 76, "what it can see", 14, GREY) + text(570, 76, "its best guess", 14, GREY)
    for k, (name, seen, guess, why, color) in enumerate(rows):
        y = 90 + k * 58
        b += line(30, y, 870, y) + text(30, y + 35, name, 16, weight=600)
        x = 230
        for q, word in enumerate(words):
            if q >= len(words) - seen:
                b += chip(x, y + 11, word, color, 78, 36, 16)[0]
            else:
                b += rect(x, y + 11, 78, 36, "#f1f1f1", "#d5d5d5", 6, 'stroke-dasharray="4 4"') + text(x + 39, y + 35, "?", 16, "#a5a5a5", "middle")
            x += 86
        b += line(500, y + 29, 548, y + 29, GREY, 2, 'marker-end="url(#a)"')
        b += text(570, y + 35, guess, 18, weight=700) + text(678, y + 35, why, 14, GREY)
    save("guessers", 900, 336, "Random guessing and counting tokens see nothing, counting pairs sees only his and guesses own, our model sees He shook his and guesses head", b)


def model_pictures(tok):
    import torch
    from generate import load
    from quantize import dequantize, quantize
    from model import rotate
    model = load("checkpoints/base.pt", "cpu")
    vectors(tok, model)
    feed_forward(tok, model)
    weight_tying(tok, model)
    guessers(tok, model)

    # 1. animated next token prediction, always taking the top choice after the first few words
    ids, frames = tok.encode("Once upon a time there was a"), []
    torch.manual_seed(1)
    for _ in range(8):
        with torch.no_grad():
            p = model(torch.tensor([ids]))[0][0, -1].softmax(-1)
        best = p.topk(5)
        pick = best.indices[torch.multinomial(best.values, 1)].item()
        frames.append((list(ids), best.indices.tolist(), best.values.tolist(), pick))
        ids = ids + [pick]
    step, b = 1.8, ""
    total = step * len(frames)
    for k, (now, top, probs, pick) in enumerate(frames):
        g, x, y = "", 40, 66
        for q, i in enumerate(now + [pick]):
            s = show(tok, i)
            w = len(s) * 9.1 + 14
            if x + w > 860:
                x, y = 40, y + 42
            g += chip(x, y - 24, s, ORANGE if q == len(now) else BLUE, w)[0]
            x += w + 5
        for r, (i, pr) in enumerate(zip(top, probs)):
            yy = 172 + r * 34
            g += text(190, yy + 16, show(tok, i), 15, anchor="end", mono=True, weight=700 if i == pick else 400)
            g += rect(204, yy, max(2, pr * 560), 22, ORANGE if i == pick else BLUE, r=4)
            g += text(204 + max(2, pr * 560) + 10, yy + 16, f"{pr * 100:.0f}%", 14)
        b += during(k * step, (k + 1) * step, total, g, rest=1 if k == len(frames) - 1 else 0)
    b = text(40, 158, "Top 5 guesses for the next token", 14, GREY) + b
    b += text(40, 366, "These are real guesses from the model trained in this post.", 14, GREY)
    save("next-token", 900, 388, "The model guesses the next token again and again", b)

    # 2. temperature
    start = tok.encode("She opened the door and saw a")
    with torch.no_grad():
        logits = model(torch.tensor([start]))[0][0, -1]
    top = logits.topk(6).indices.tolist()
    b = text(40, 36, "She opened the door and saw a ...", 16, weight=600)
    for k, (t, note) in enumerate([(0.3, "careful"), (0.8, "balanced"), (1.5, "wild")]):
        x0, p = 40 + k * 285, (logits / t).softmax(-1)
        b += text(x0, 68, f"temperature {t}", 15, weight=600) + text(x0 + 122, 68, note, 14, GREY)
        for r, i in enumerate(top):
            pr, y = p[i].item(), 86 + r * 32
            b += text(x0 + 78, y + 15, show(tok, i), 13, anchor="end", mono=True) + rect(x0 + 86, y, max(2, pr * 130), 20, BLUE, r=4)
            b += text(x0 + 86 + max(2, pr * 130) + 7, y + 15, f"{pr * 100:.0f}%" if pr >= 0.005 else "<1%", 13)
    save("temperature", 900, 300, "The same guesses at three temperatures", b)

    # 3. real attention map, averaged over heads, for the block that looks least at the first token
    sent = tok.encode("The little girl took her basket and ran to her mother")
    with torch.no_grad():
        x = model.embed(torch.tensor([sent]))
        T, maps = len(sent), []
        cos, sin = model.cos[:T], model.sin[:T]
        for bl in model.blocks:
            q, kk, _ = bl.attention.qkv(bl.norm1(x)).chunk(3, -1)
            q, kk = [rotate(v.view(1, T, model.cfg.heads, -1).transpose(1, 2), cos, sin) for v in (q, kk)]
            s = q @ kk.transpose(-2, -1) / q.shape[-1] ** 0.5
            s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf")).softmax(-1)[0]
            maps.append(s)
            x = bl(x, cos, sin)
    layer = min(range(len(maps)), key=lambda i: maps[i][:, 1:, 0].mean().item() + maps[i].diagonal(dim1=-2, dim2=-1).mean().item())
    m = maps[layer].mean(0)
    c, x0, y0 = 34, 150, 112
    b = text(40, 34, f"Real attention in block {layer + 1} of the trained model (average of all heads)", 16, weight=600)
    for r in range(T):
        b += text(x0 - 10, y0 + r * c + 22, show(tok, sent[r]), 13, anchor="end", mono=True)
        b += text(0, 0, show(tok, sent[r]), 13, mono=True, extra=f'transform="translate({x0 + r * c + 12} {y0 - 8}) rotate(-45)"')
        for q in range(T):
            v = m[r, q].item()
            b += rect(x0 + q * c, y0 + r * c, c - 2, c - 2, BLUE if q <= r else "#f4f4f4", r=3, extra=f'fill-opacity="{n(0.04 + 0.96 * min(1, v / 0.6)) if q <= r else 1}"')
    xx = x0 + T * c + 36
    row = [show(tok, i) for i in sent].index("␣to")
    b += rect(x0 - 4, y0 + row * c - 4, T * c + 6, c + 6, "none", INK, 6, 'stroke-width="2"')

    def shade(v):
        return f'fill-opacity="{n(0.04 + 0.96 * min(1, v / 0.6))}"'

    b += text(xx, y0 + 14, "How to read it", 15, weight=600)
    for k, s in enumerate(["Row: the token being processed.", "Column: a token it can look at.", "Each row adds up to 100%."]):
        b += text(xx, y0 + 40 + k * 21, s, 14, GREY)
    b += text(xx, y0 + 126, "Example: the outlined row, “to”", 14, weight=600)
    weights = m[row, :row + 1]
    for k, q in enumerate(weights.topk(3).indices.tolist()):
        y = y0 + 142 + k * 28
        b += rect(xx, y, 20, 20, BLUE, r=3, extra=shade(weights[q].item()))
        b += text(xx + 30, y + 15, f"{weights[q].item() * 100:.0f}% on", 14) + text(xx + 84, y + 15, show(tok, sent[q]), 14, mono=True)
        if show(tok, sent[q]) == "␣b":
            b += text(xx + 108, y + 15, "(from “basket”)", 14, GREY)
    rest = 100 - sum(round(v * 100) for v in weights.topk(3).values.tolist())
    b += text(xx + 30, y0 + 241, f"{rest}% spread over the others", 14, GREY)
    b += text(xx, y0 + 288, "Colours", 14, weight=600)
    for k in range(5):
        b += rect(xx + k * 24, y0 + 302, 22, 20, BLUE, r=3, extra=shade(k * 0.15))
    b += text(xx, y0 + 340, "0%", 13, GREY) + text(xx + 118, y0 + 340, "60% or more", 13, GREY, "middle")
    b += rect(xx, y0 + 360, 20, 20, "#f4f4f4", LINE, 3) + text(xx + 30, y0 + 375, "future token, blocked", 14, GREY)
    save("attention-map", 900, y0 + T * c + 26, "Attention weights from the trained model", b)
    print("attention map block", layer + 1)

    # 4. embedding lookup
    table, i = model.embed.weight.detach(), tok.encode(" little")[0]
    dim, c, rh, x0, y0 = model.cfg.dim, 34, 32, 246, 110
    columns = [(x0 + q * c, q) for q in range(10)] + [(x0 + (q + 11.2) * c, dim - 2 + q) for q in range(2)]
    right, big = columns[-1][0] + c - 3, table[i].abs().max().item() * 0.5
    b = chip(36, y0 + 2 * rh + 1, "␣little", BLUE, h=28)[0]
    mid = y0 + 2 * rh + 15
    b += line(124, mid, 150, mid, GREY, 1.5, 'marker-end="url(#a)"') + text(176, mid + 6, str(i), 17, anchor="middle", mono=True, weight=600)
    b += line(202, mid, 238, mid, GREY, 1.5, 'marker-end="url(#a)"')
    both = 'marker-start="url(#a)" marker-end="url(#a)"'
    b += text((x0 + right) / 2, 32, f"{dim} numbers in each row", 15, anchor="middle", weight=600) + line(x0, 46, right, 46, INK, 1.5, both)
    gap = x0 + 10 * c + 0.6 * c - 2
    for x, q in columns:
        if q < 3 or q >= dim - 2:
            b += text(x + c / 2 - 1.5, 68, str(q + 1), 13, GREY, "middle")
    b += text(gap, 68, "...", 15, GREY, "middle", 700)
    for r in range(5):
        row, hit, y = i + r - 2, r == 2, y0 + r * rh
        for x, q in columns:
            v = table[row, q].item()
            shade = (0.15 + 0.75 * min(1, abs(v) / big)) * (1 if hit else 0.35)
            b += rect(x, y, c - 3, rh - 3, BLUE if v > 0 else ORANGE, r=3, extra=f'fill-opacity="{n(shade)}"')
        b += text(gap, y + 18, "...", 16, INK if hit else GREY, "middle", 700)
        b += text(right + 14, y + 20, f"row {row}", 13, INK if hit else GREY, weight=600 if hit else 400)
    bottom = y0 + 5 * rh
    for yy in (y0 - 22, bottom + 7):                           # three dots on top of each other: more rows
        for k in range(3):
            for x in (x0 + 4.5 * c, right + 34):
                b += f'<circle cx="{n(x)}" cy="{yy + k * 6}" r="1.8" fill="{GREY}"/>'
    b += rect(x0 - 5, y0 + 2 * rh - 5, right - x0 + 10, rh + 7, "none", INK, 6, 'stroke-width="2"')
    b += line(right + 78, y0 - 24, right + 78, bottom + 22, INK, 1.5, both)
    b += text(right + 92, mid, f"{tok.vocab_size:,} rows", 15, weight=600) + text(right + 92, mid + 20, "one per token", 13, GREY)
    save("embedding", 900, bottom + 48, "A token id picks one row of 256 numbers from an embedding table with 2,048 rows", b)

    # 5. quantization: real weights on a number line
    w = model.blocks[0].attention.qkv.weight[:1].detach()
    span = w.abs().max().item()
    X = lambda a: 450 + a / span * 380
    b = ""
    for k, (bits, label) in enumerate([(None, "32 bit: any value is allowed"), (4, "4 bit: only 15 values"), (2, "2 bit: only 3 values")]):
        y = 66 + k * 78
        vals = w if bits is None else dequantize(*quantize(w, bits))
        b += text(70, y - 24, label, 15, weight=600) + line(70, y, 830, y, "#cccccc", 1.5)
        for a in vals[0, :60].tolist():
            b += f'<circle cx="{n(X(a))}" cy="{y}" r="5" fill="{BLUE}" fill-opacity="0.45"/>'
    b += text(70, 262, "60 real weights from the trained model. With fewer bits, many of them land on the same value.", 14, GREY)
    save("quantization", 900, 284, "Weights rounded to fewer and fewer allowed values", b)


def main():
    OUT.mkdir(exist_ok=True)
    tok = Tokenizer.load("data/tokenizer.json")
    tensor(), gradient(), data_split(), neural_network(), batch(tok), tokenize(tok), bpe(tok), shift(tok), attention(), softmax_steps(), mask(), rotation(), rope(), rope_distance(), block(), training_loop(), logloss(), silu_curve(), descent(), model_stages(), sft_mask(tok), top_p(), kv_cache()
    if "--concepts" not in sys.argv:
        lr_compare(), schedule(), overfit(), loss_curve(), sft_result(), model_pictures(tok)
    print(len(list(OUT.glob("*.svg"))), "pictures")


if __name__ == "__main__":
    main()
