#!/usr/bin/env python3
"""record.py — record your own voice for a personal wake-word model.

First time, name your phrases (one or more):
    ./record.py --phrase "start dictation" --phrase "stop dictation"
After that the phrases are remembered (data/phrases.json):
    ./record.py              the full plan: 40 takes of each phrase, 30 near-misses, 60 s of room sound
    ./record.py --short      a quick session: 15 of each phrase, 10 near-misses
    ./record.py --talk 10    10 minutes of you talking normally (the model learns to ignore it)
    ./record.py --background-only   just 60 s of your room as it usually sounds (quiet is fine)
    ./record.py --count      how many takes are saved

Each take shows the phrase and a way to say it (normal, quietly, fast, slowly...), beeps, and records
2.5 s. Keys: Enter = keep  r = redo  p = play back  s = skip  q = save and quit. Takes are saved as you
go; run it again any time to add more. Near-misses are things that sound a bit like your phrases
("start", "dictation", "start the station"...), so the model learns to ignore them.

Needs: Linux with arecord/aplay (alsa-utils), Python 3 with numpy.
Options: --mic DEVICE (default: $WAKE_MIC or "default"), --data DIR (default ./data),
--pause-cmd / --resume-cmd: commands run before/after recording (e.g. to stop another program
that is using the microphone).
"""
import argparse
import json
import os
import random
import re
import select
import subprocess
import sys
import termios
import time
import tty
import wave
from pathlib import Path

import numpy as np

RATE, SECONDS = 16000, 2.5
HINTS = ["normal", "normal", "normal", "quietly", "a bit louder", "fast", "slowly",
         "turned away from the mic", "tired / mumbling", "like the end of a sentence"]
FILLERS = ["the", "a new", "my", "that", "it", "this", "and", "please", "now", "again"]
GENERIC_NEAR = ["okay", "hello there", "what time is it", "let me think", "start", "stop", "station",
                "addition", "dictionary", "sophistication", "edition", "section", "nation"]
BACKGROUND_SECONDS = 60


def slug(phrase):
    return re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")


def near_misses(phrases):
    """Things that sound like parts of the phrases but aren't them."""
    out = set(GENERIC_NEAR)
    for p in phrases:
        words = p.split()
        out.update(words)                                         # each word alone
        if len(words) > 1:
            out.add(f"{words[0]} {random.choice(FILLERS)} {words[-1]}")
            for f in random.sample(FILLERS, 3):
                out.add(f"{words[0]} {f}")                        # right start, wrong end
                out.add(f"{f} {words[-1]}")                       # wrong start, right end
    return sorted(o for o in out if o.lower() not in {p.lower() for p in phrases})


class Recorder:
    def __init__(self, data, mic):
        self.data, self.mic = Path(data), mic

    def counts(self, phrases):
        labels = [slug(p) for p in phrases] + ["near_miss", "background", "other"]
        return {lab: len(list((self.data / lab).glob("*.wav"))) for lab in labels}

    def record(self, seconds):
        r = subprocess.run(["arecord", "-q", "-D", self.mic, "-f", "S16_LE", "-r", str(RATE), "-c", "1",
                            "-t", "raw", "-d", str(int(np.ceil(seconds)))], capture_output=True)
        if r.returncode != 0 or not r.stdout:
            raise RuntimeError(f"the microphone {self.mic!r} gave no audio: "
                               f"{r.stderr.decode(errors='replace').strip()[-200:]} (try --mic, see arecord -L)")
        return np.frombuffer(r.stdout, np.int16)[: int(seconds * RATE)]

    def save(self, label, pcm, phrase, hint):
        d = self.data / label
        d.mkdir(parents=True, exist_ok=True)
        name = f"{label}-{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.wav"
        with wave.open(str(d / name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        loud, floor = level(pcm)
        with open(self.data / "index.jsonl", "a") as f:
            f.write(json.dumps({"file": f"{label}/{name}", "label": label, "phrase": phrase, "hint": hint,
                                "loudest": round(loud, 4), "floor": round(floor, 4),
                                "date": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def level(pcm):
    """(loudest, quietest-10%) 20 ms RMS as fractions of full scale."""
    f = pcm[: len(pcm) // 320 * 320].astype(np.float32).reshape(-1, 320) / 32768
    if len(f) == 0:
        return 0.0, 0.0
    rms = np.sqrt((f ** 2).mean(1))
    return float(rms.max()), float(np.percentile(rms, 10))


def play(pcm):
    subprocess.run(["aplay", "-q", "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"],
                   input=pcm.tobytes(), stderr=subprocess.DEVNULL)


def beep(freq=880, ms=120):
    t = np.arange(int(RATE * ms / 1000)) / RATE
    env = np.minimum(1, np.minimum(t, t[::-1]) * 200)
    play((0.3 * np.sin(2 * np.pi * freq * t) * env * 32767).astype(np.int16))


def key():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while select.select([sys.stdin], [], [], 0)[0]:          # drop keys pressed while recording
            os.read(fd, 1)
        return os.read(fd, 1).decode(errors="replace").lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def take(rec, label, phrase, hint, n, total):
    while True:
        print(f"\n  [{n}/{total}]  Say:   \033[1m{phrase.upper()}\033[0m      ({hint})")
        time.sleep(0.6)
        beep()
        pcm = rec.record(SECONDS)
        loud, _ = level(pcm)
        if loud < 0.02:
            print("  …didn't hear anything (too quiet). r = redo, s = skip.")
        elif loud > 0.95:
            print("  …too loud (clipped). r = redo, Enter = keep anyway.")
        else:
            print(f"  got it (level {loud:.2f}).  Enter = keep · r = redo · p = play back · s = skip · q = quit")
        while (k := key()) == "p":
            play(pcm)
        if k in ("\n", "\r", " "):
            rec.save(label, pcm, phrase, hint)
            return True
        if k == "s":
            return True
        if k == "q":
            return False


def load_phrases(data, given):
    f = Path(data) / "phrases.json"
    if given:
        Path(data).mkdir(parents=True, exist_ok=True)
        old = json.loads(f.read_text()) if f.exists() else []
        phrases = old + [p.strip() for p in given if p.strip() and p.strip() not in old]
        f.write_text(json.dumps(phrases, indent=1))
        return phrases
    if f.exists():
        return json.loads(f.read_text())
    sys.exit('No phrases yet. Name them first, e.g.:  ./record.py --phrase "start dictation"')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phrase", action="append", default=[], help="a wake phrase (repeatable; remembered)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--mic", default=os.environ.get("WAKE_MIC", "default"))
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--takes", type=int, help="takes of each phrase (default 40, --short 15)")
    ap.add_argument("--talk", type=float, metavar="MINUTES", help="record yourself talking normally")
    ap.add_argument("--background-only", action="store_true")
    ap.add_argument("--no-background", action="store_true")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--pause-cmd", help="shell command to run before recording")
    ap.add_argument("--resume-cmd", help="shell command to run afterwards")
    a = ap.parse_args()
    phrases = load_phrases(a.data, a.phrase)
    rec = Recorder(a.data, a.mic)
    if a.count:
        for lab, n in rec.counts(phrases).items():
            print(f"  {lab:<20} {n}")
        return
    if a.pause_cmd:
        subprocess.run(a.pause_cmd, shell=True)
    try:
        if a.talk:
            print(f"Talk normally for {a.talk:g} minutes: read something aloud, describe your day, anything."
                  f"\nDon't say {', '.join(repr(p) for p in phrases)}. Press any key to start (q to cancel).")
            if key() == "q":
                return
            beep()
            left = a.talk * 60
            while left > 0:
                chunk = min(30, left)
                rec.save("other", rec.record(chunk), None, "talking")
                left -= chunk
                print(f"  {max(0, left) / 60:.1f} min to go")
            beep(660)
            return
        if a.background_only:
            print(f"{BACKGROUND_SECONDS} s of your room as it usually sounds. Don't talk. Press any key (q to cancel).")
            if key() != "q":
                beep(); rec.save("background", rec.record(BACKGROUND_SECONDS), None, "room"); beep(660)
                print("  saved.")
            return
        takes = a.takes or (15 if a.short else 40)
        near = near_misses(phrases)
        jobs = [(slug(p), p, random.choice(HINTS)) for p in phrases for _ in range(takes)]
        jobs += [("near_miss", random.choice(near), random.choice(HINTS)) for _ in range(10 if a.short else 30)]
        random.shuffle(jobs)
        print(__doc__.split("\n\n")[2] if len(__doc__.split("\n\n")) > 2 else "")
        print(f"\n{len(jobs)} takes, mixed order. Speak after the beep. Press any key to begin (q to cancel).")
        if key() == "q":
            return
        for n, (label, phrase, hint) in enumerate(jobs, 1):
            if not take(rec, label, phrase, hint, n, len(jobs)):
                print("\nSaved. Run it again any time to add more.")
                return
        if not a.no_background:
            print(f"\nLast step: {BACKGROUND_SECONDS} s of your room as it usually sounds. A quiet room is fine; "
                  "don't talk. Press any key to start (s to skip).")
            if key() != "s":
                beep(); rec.save("background", rec.record(BACKGROUND_SECONDS), None, "room"); beep(660)
        print("\nAll done.")
    except RuntimeError as exc:
        print(f"\n{exc}")
    except KeyboardInterrupt:
        print("\nStopped; takes so far are saved.")
    finally:
        if a.resume_cmd:
            subprocess.run(a.resume_cmd, shell=True)
        print("Saved: " + ", ".join(f"{k} {v}" for k, v in rec.counts(phrases).items()))


if __name__ == "__main__":
    main()
