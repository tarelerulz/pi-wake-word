#!/usr/bin/env python3
"""train.py — train (or fine-tune) your personal wake-word model, then test it honestly.

    python3 train.py                         train from your recordings in ./data (20-40 min on a Pi 400)
    python3 train.py --negatives ~/audio     also learn to ignore every .wav under ~/audio (more is better)
    python3 train.py --finetune              continue from data/model/model.pt, ~15 min; use after
                                             confirm.py has added real live tries

Writes data/model/model.pt (PyTorch), data/model/model.npz (for kws.py / listen.py) and results.json.

What it learns from (folders made by record.py / confirm.py):
  data/<phrase>/            your takes of each phrase
  data/live_confirmed/<phrase>/   real tries the live listener heard (most valuable: same mic, same cut)
  data/near_miss/  data/other/  data/background/  data/live_confirmed/other/  --negatives DIR
                            things it must ignore
Examples are made fresh every round: time shift, speed 0.9-1.1x, volume 0.5-2x, other sound mixed in at
3-25 dB, word starts clipped (like a live voice detector does), half-phrases ("start", "dictation") as
"ignore", and SpecAugment (blanked time/frequency stripes).

The test at the end uses takes the model never trained on: a fifth of each phrase's takes and of the
near-misses, and the last fifth of every "ignore" recording. It reports, for several thresholds, how many
phrases it heard and how many false triggers per hour of other sound.

Needs: Python 3 with numpy and PyTorch (CPU is fine).
"""
import argparse
import glob
import json
import random
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kws import RATE, WIN, MELS, logmel, windows   # noqa: E402

sys.stdout.reconfigure(line_buffering=True)


def slug(phrase):
    import re
    return re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")

# ---------------------------------------------------------------- audio helpers

def load(path):
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        a = np.frombuffer(w.readframes(n), np.int16).astype(np.float32) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(1)
    if sr != RATE:
        a = np.interp(np.arange(0, len(a), sr / RATE), np.arange(len(a)), a).astype(np.float32)
    return a


def trim(a):
    """The loud part of a take, with 80 ms either side."""
    f = a[: len(a) // 160 * 160].reshape(-1, 160)
    if len(f) == 0:
        return a
    e = np.sqrt((f ** 2).mean(1))
    on = np.nonzero(e > 0.15 * e.max())[0]
    if len(on) == 0:
        return a
    s, t = int(on[0] * 160), int((on[-1] + 1) * 160)
    return a[max(0, s - 1280):min(len(a), t + 1280)]


def place(seg):
    """seg at a random place in a 1.5 s window."""
    if len(seg) >= WIN:
        s = (len(seg) - WIN) // 2
        return seg[s:s + WIN].copy()
    out = np.zeros(WIN, np.float32)
    lo, hi = int(0.03 * RATE), max(int(0.03 * RATE), WIN - len(seg) - int(0.03 * RATE))
    off = random.randint(lo, hi)
    out[off:off + len(seg)] = seg[: WIN - off]
    return out


def speed(seg, f):
    return np.interp(np.arange(0, len(seg) - 1, f), np.arange(len(seg)), seg).astype(np.float32)


def wavs(d):
    return sorted(glob.glob(str(Path(d) / "**" / "*.wav"), recursive=True))


def split(paths, frac=0.2, minimum=2, seed=1):
    paths = paths[:]
    random.Random(seed).shuffle(paths)
    n = min(len(paths) - 1, max(minimum, int(len(paths) * frac))) if len(paths) > 1 else 0
    return paths[n:], paths[:n]

# ---------------------------------------------------------------- data

class Data:
    def __init__(self, data, extra_negatives=()):
        data = Path(data)
        pf = data / "phrases.json"
        if not pf.exists():
            sys.exit(f"{pf} not found: record some takes first (./record.py --phrase \"...\").")
        self.phrases = json.loads(pf.read_text())
        self.labels = [slug(p) for p in self.phrases] + ["other"]
        self.pos, self.pos_test, self.live, self.live_test = {}, {}, {}, {}
        for i, lab in enumerate(self.labels[:-1]):
            tr, te = split(wavs(data / lab))
            if not tr:
                sys.exit(f"no takes of {self.phrases[i]!r} in {data / lab}: record some first.")
            self.pos[i] = [trim(load(p)) for p in tr]
            self.pos_test[i] = te
            ltr, lte = split(wavs(data / "live_confirmed" / lab), frac=0.33, minimum=1)
            self.live[i] = [trim(load(p)) for p in ltr]
            self.live_test[i] = lte
        tr, self.near_test = split(wavs(data / "near_miss"))
        self.near = [trim(load(p)) for p in tr]
        neg_files = (wavs(data / "other") + wavs(data / "background") + wavs(data / "live_confirmed" / "other")
                     + [p for d in extra_negatives for p in wavs(d)])
        self.neg, self.neg_test = [], []
        for p in neg_files:                       # last fifth of each recording is kept for testing
            a = load(p)
            cut = int(len(a) * 0.8)
            if cut > WIN:
                self.neg.append(a[:cut])
            if len(a) - cut > WIN:
                self.neg_test.append(a[cut:])
            elif len(a) <= WIN * 1.25:            # short clips: whole clip to one side
                (self.neg_test if random.Random(p).random() < 0.2 else self.neg).append(np.resize(a, WIN + 1))
        if not self.neg:
            print("note: no 'ignore' recordings yet (record.py --talk 10 helps a lot); using the room sound "
                  "before each beep only.")
        self.quiet = [load(p)[: int(0.35 * RATE)] for i in self.pos_test for p in wavs(data / self.labels[i])]
        self.neg_seconds = sum(len(a) for a in self.neg) / RATE

    def crop(self):
        if not self.neg:
            return np.resize(random.choice(self.quiet), WIN) * random.uniform(0.5, 2)
        a = random.choice(self.neg)
        s = random.randint(0, max(0, len(a) - WIN))
        return np.resize(a[s:s + WIN], WIN).copy()

    def noisy(self, x):
        x = x * random.uniform(0.5, 2.0)
        if random.random() < 0.6:
            n = self.crop()
            px, pn = (x ** 2).mean() + 1e-9, (n ** 2).mean() + 1e-9
            x = x + n * np.sqrt(px / pn / 10 ** (random.uniform(3, 25) / 10))
        x = x + np.random.randn(WIN).astype(np.float32) * random.uniform(0, 0.003)
        return np.clip(x, -1, 1).astype(np.float32)

    def example(self, kind):
        other = len(self.labels) - 1
        if kind < other:
            live = self.live[kind] and random.random() < 0.33
            seg = random.choice(self.live[kind] if live else self.pos[kind])
            seg = speed(seg, random.uniform(0.9, 1.1))
            if not live and random.random() < 0.5:                  # a live voice detector clips word starts
                seg = seg[int(random.uniform(0, 0.12) * RATE):]
            return self.noisy(place(seg)), kind
        r = random.random()
        if r < 0.45:
            x = self.crop() * random.uniform(0.3, 2.0)
        elif r < 0.65 and self.near:
            x = place(speed(random.choice(self.near), random.uniform(0.9, 1.1)))
        elif r < 0.85:                                              # half a phrase
            seg = random.choice(self.pos[random.randrange(other)])
            c = int(len(seg) * random.uniform(0.35, 0.55))
            x = place(seg[:c] if random.random() < 0.5 else seg[c:])
        else:
            x = np.resize(random.choice(self.quiet), WIN) * random.uniform(0.5, 3.0)
        return self.noisy(x), other


def features(batch, augment=False):
    f = np.stack([logmel(x).T for x in batch])
    f = (f - f.mean(axis=(1, 2), keepdims=True)) / (f.std(axis=(1, 2), keepdims=True) + 1e-5)
    if augment:                                                     # SpecAugment
        for b in range(len(f)):
            for _ in range(2):
                w = random.randint(0, 20); t0 = random.randint(0, f.shape[2] - w); f[b, :, t0:t0 + w] = 0
                h = random.randint(0, 6); f0 = random.randint(0, MELS - h); f[b, f0:f0 + h, :] = 0
    return torch.from_numpy(f[:, None])

# ---------------------------------------------------------------- model

class DS(nn.Sequential):
    def __init__(self, c, stride):
        super().__init__(nn.Conv2d(c, c, 3, stride, 1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                         nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())


class Model(nn.Module):
    """Depthwise-separable CNN, ~15k weights at 64 channels with 2 phrases."""
    def __init__(self, n_classes, c=64):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                                  DS(c, 2), DS(c, 2), DS(c, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.head(self.body(x))


def export_npz(model, labels, path):
    """Fold BatchNorm into the convolutions; save plain arrays for kws.py."""
    def fold(conv, bn):
        g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().numpy()
        return ((conv.weight.detach().numpy() * g[:, None, None, None]).astype(np.float32),
                (bn.bias.detach().numpy() - bn.running_mean.numpy() * g).astype(np.float32))
    mods = list(model.body)
    layers = [(mods[0], mods[1], 0, 2)]
    for d in mods[3:6]:
        layers += [(d[0], d[1], 1, d[0].stride[0]), (d[3], d[4], 2, 1)]
    out = {"labels": np.array(labels), "n_layers": np.array(len(layers))}
    for n, (conv, bn, kind, stride) in enumerate(layers):
        out[f"w{n}"], out[f"b{n}"] = fold(conv, bn)
        out[f"kind{n}"], out[f"stride{n}"] = np.array(kind), np.array(stride)
    out["head_w"], out["head_b"] = model.head[1].weight.detach().numpy(), model.head[1].bias.detach().numpy()
    np.savez(path, **out)

# ---------------------------------------------------------------- test

@torch.no_grad()
def stream_probs(model, a):
    ws = windows(a)
    return torch.cat([torch.softmax(model(features(ws[i:i + 64])), 1) for i in range(0, len(ws), 64)]).numpy()


def triggers(p, cls, thr, hold=2, refractory=20):
    n, run, dead = 0, 0, 0
    for v in p[:, cls]:
        if dead:
            dead -= 1
            continue
        run = run + 1 if v >= thr else 0
        if run >= hold:
            n, run, dead = n + 1, 0, refractory
    return n


def evaluate(model, data, thresholds=(0.5, 0.7, 0.8, 0.9)):
    model.eval()
    k = len(data.labels) - 1
    res = {"thresholds": list(thresholds), "heard": {}, "live_heard": {}, "confused": {}}
    for i in range(k):
        ps = [stream_probs(model, load(p)) for p in data.pos_test[i]]
        res["heard"][data.labels[i]] = [[sum(triggers(p, i, t) > 0 for p in ps), len(ps)] for t in thresholds]
        res["confused"][data.labels[i]] = [sum(any(triggers(p, j, t) for j in range(k) if j != i) for p in ps)
                                           for t in thresholds]
        ls = [stream_probs(model, load(p)) for p in data.live_test[i]]
        if ls:
            res["live_heard"][data.labels[i]] = [[sum(triggers(p, i, t) > 0 for p in ls), len(ls)] for t in thresholds]
    nm = [stream_probs(model, load(p)) for p in data.near_test]
    res["near_miss_fires"] = [[sum(sum(triggers(p, j, t) for j in range(k)) > 0 for p in nm), len(nm)] for t in thresholds]
    secs, counts = 0.0, np.zeros(len(thresholds))
    for a in data.neg_test:
        secs += len(a) / RATE
        pr = stream_probs(model, a)
        counts += [sum(triggers(pr, j, t) for j in range(k)) for t in thresholds]
    res["ignore_test_minutes"] = round(secs / 60, 1)
    res["false_per_hour"] = [round(c / secs * 3600, 1) if secs else None for c in counts]
    return res


def report(res, labels):
    th = res["thresholds"]
    print(f"\nTest on recordings it never trained on ({res['ignore_test_minutes']} min of 'ignore' sound):")
    print("  threshold            " + "".join(f"{t:>8}" for t in th))
    for lab in labels[:-1]:
        print(f"  {lab[:18]:<18} heard " + "".join(f"{h:>4}/{n:<3}" for h, n in res["heard"][lab]))
        if lab in res["live_heard"]:
            print(f"  {'  live tries':<18} heard " + "".join(f"{h:>4}/{n:<3}" for h, n in res["live_heard"][lab]))
        print(f"  {'  taken as another':<24}" + "".join(f"{c:>8}" for c in res["confused"][lab]))
    print("  near-misses that fired  " + "".join(f"{h:>4}/{n:<3}" for h, n in res["near_miss_fires"]))
    fp = res["false_per_hour"]
    print("  false triggers per hour " + "".join(f"{('-' if v is None else v):>8}" for v in fp))
    print("Pick the lowest threshold with 0 false triggers and near-misses you can live with; "
          "pass it to listen.py --threshold.")

# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--negatives", action="append", default=[], metavar="DIR",
                    help="extra folder of .wav files to learn to ignore (repeatable)")
    ap.add_argument("--finetune", nargs="?", const="", metavar="MODEL",
                    help="continue from MODEL (default data/model/model.pt): 15 rounds at a lower rate")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=40, help="batches per round")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = Path(a.data) / "model"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = Data(a.data, a.negatives)
    k = len(data.labels)
    print("phrases: " + ", ".join(f"{p!r} {len(data.pos[i])} takes (+{len(data.pos_test[i])} for the test)"
                                  + (f", {len(data.live[i])} live tries (+{len(data.live_test[i])})" if data.live[i] or data.live_test[i] else "")
                                  for i, p in enumerate(data.phrases)))
    print(f"near-misses {len(data.near)} (+{len(data.near_test)}); 'ignore' sound {data.neg_seconds / 60:.1f} min")
    model = Model(k, a.channels)
    epochs, peak = a.epochs, 3e-3
    if a.finetune is not None:
        src = a.finetune or str(out / "model.pt")
        model.load_state_dict(torch.load(src))
        epochs, peak = min(a.epochs, 15), 1e-3
        print(f"fine-tuning from {src}")
    print(f"model: {sum(p.numel() for p in model.parameters())} weights, {epochs} rounds")
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, peak, total_steps=epochs * a.steps)
    lossf = nn.CrossEntropyLoss()
    bs = 64
    per_phrase = bs // 2 // (k - 1)
    for ep in range(epochs):
        model.train()
        tot = right = seen = 0
        for _ in range(a.steps):
            kinds = [i for i in range(k - 1) for _ in range(per_phrase)]
            kinds += [k - 1] * (bs - len(kinds))
            ex = [data.example(c) for c in kinds]
            x, y = features([e[0] for e in ex], augment=True), torch.tensor([e[1] for e in ex])
            o = model(x)
            loss = lossf(o, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); right += (o.argmax(1) == y).sum().item(); seen += len(y)
        if ep % 5 == 4 or ep == epochs - 1:
            print(f"  round {ep + 1:3d}/{epochs}  loss {tot / seen:.3f}  training accuracy {right / seen:.1%}  "
                  f"({time.time() - t0:.0f} s)")
    model.eval()
    torch.save(model.state_dict(), out / "model.pt")
    export_npz(model, data.labels, out / "model.npz")
    res = evaluate(model, data)
    res.update(labels=data.labels, phrases=data.phrases, weights=sum(p.numel() for p in model.parameters()),
               seconds=round(time.time() - t0), finetuned=a.finetune is not None)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    report(res, data.labels)
    print(f"\nSaved {out / 'model.pt'}, {out / 'model.npz'} and results.json ({time.time() - t0:.0f} s).")


if __name__ == "__main__":
    main()
