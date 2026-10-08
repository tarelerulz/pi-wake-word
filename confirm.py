#!/usr/bin/env python3
"""confirm.py — go through the sounds listen.py saved and say which ones were really your phrases.

    ./confirm.py

For each saved sound it shows the model's scores and plays it. Keys:
    1, 2, ...  it was phrase 1, 2, ... (listed at the start)
    n          not one of my phrases (it becomes an example to ignore)
    p          play it again      s  skip (decide later)      q  quit
Marked sounds are copied to data/live_confirmed/<phrase>/ (or .../other/) and are kept for good;
data/live/ itself is cleared after 7 days. Then fine-tune:  python3 train.py --finetune
"""
import argparse
import json
import os
import select
import shutil
import subprocess
import sys
import termios
import tty
from pathlib import Path


def key():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while select.select([sys.stdin], [], [], 0)[0]:
            os.read(fd, 1)
        return os.read(fd, 1).decode(errors="replace").lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def play(path):
    subprocess.run(["aplay", "-q", str(path)], stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--no-play", action="store_true", help="don't play each sound automatically")
    a = ap.parse_args()
    data = Path(a.data)
    import re
    phrases = json.loads((data / "phrases.json").read_text())
    labels = [re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_") for p in phrases]
    done_file = data / "live_confirmed" / "reviewed.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = []
    for j in sorted((data / "live").glob("????-??-??/live.jsonl")):
        for line in j.read_text().splitlines():
            r = json.loads(line)
            key_ = f"{j.parent.name}/{r['file']}"
            if key_ not in done and (j.parent / r["file"]).exists():
                todo.append((key_, j.parent / r["file"], r.get("scores", {})))
    if not todo:
        print("Nothing new to review. listen.py saves sounds as you use it.")
        return
    print(f"{len(todo)} sounds to review. Phrases: " + "   ".join(f"{i + 1} = {p!r}" for i, p in enumerate(phrases))
          + "   n = none of them")
    done_file.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    for n, (k, path, scores) in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {k}   " + "  ".join(f"{lab} {v:.0%}" for lab, v in scores.items()))
        if not a.no_play:
            play(path)
        while (c := key()) == "p":
            play(path)
        if c == "q":
            break
        if c == "s":
            continue
        if c == "n":
            target = "other"
        elif c.isdigit() and 1 <= int(c) <= len(labels):
            target = labels[int(c) - 1]
        else:
            print("  (not a choice; skipped)")
            continue
        dest = data / "live_confirmed" / target
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest / (k.replace("/", "-")))
        with open(done_file, "a") as f:
            f.write(k + "\n")
        counts[target] = counts.get(target, 0) + 1
        print(f"  -> {target}")
    if counts:
        print("\nAdded: " + ", ".join(f"{v} {k}" for k, v in counts.items())
              + ".  Now fine-tune:  python3 train.py --finetune")


if __name__ == "__main__":
    main()
