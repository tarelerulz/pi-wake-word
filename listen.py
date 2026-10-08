#!/usr/bin/env python3
"""listen.py — listen on the microphone and run a command when you say one of your phrases.

    ./listen.py --on "start dictation=notify-send 'starting'" --on "stop dictation=pkill -f my-dictation"
    ./listen.py                     just show what it hears (no commands)
    ./listen.py --wav test.wav      read a file instead of the mic (for testing)

Every short sound (<= 4 s) is cut out with a simple loudness-based voice detector and given to the
model; it prints how sure the model was for each phrase. When a phrase reaches --threshold its command
runs (through the shell, with WAKE_PHRASE and WAKE_SCORE set).

With --save-live (on by default) each short sound is kept in data/live/<date>/ for 7 days. Then run
./confirm.py, mark which sounds really were your phrases, and fine-tune (python3 train.py --finetune):
real tries cut by this listener are what the model learns most from.

Options: --model (default data/model/model.npz), --threshold (default 0.8), --mic, --data,
--min-level (quietest sound that counts as speech, default 0.004), --no-save-live.
Needs: Linux with arecord, Python 3 with numpy.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kws import KWS, RATE   # noqa: E402

FRAME = 480                  # 30 ms
PRE_ROLL, END_SILENCE, MIN_SPEECH, MAX_SOUND = 0.25, 0.4, 0.25, 4.0
KEEP_DAYS = 7


def frames_from_mic(mic):
    rec = subprocess.Popen(["arecord", "-q", "-D", mic, "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"],
                           stdout=subprocess.PIPE)
    try:
        while True:
            data = rec.stdout.read(FRAME * 2)
            if len(data) < FRAME * 2:
                sys.exit(f"the microphone {mic!r} stopped giving audio (see arecord -L, --mic)")
            yield np.frombuffer(data, np.int16).astype(np.float32) / 32768
    finally:
        rec.terminate()


def frames_from_wav(path, realtime=False):
    with wave.open(str(path)) as w:
        if w.getframerate() != RATE or w.getnchannels() != 1:
            sys.exit(f"{path}: needs 16 kHz mono")
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    a = np.concatenate([np.zeros(RATE // 2, np.float32), a, np.zeros(RATE, np.float32)])
    for i in range(0, len(a) - FRAME + 1, FRAME):
        if realtime:
            time.sleep(FRAME / RATE)
        yield a[i:i + FRAME]


def sounds(frames, min_level=0.004):
    """Cut a stream of 30 ms frames into separate sounds: speech starts when a frame is clearly louder
    than the background (which is tracked as it goes), ends after END_SILENCE of quiet. Sounds longer
    than MAX_SOUND are skipped whole (wake phrases are short)."""
    floor, buf, active, quiet, too_long = None, [], False, 0, False
    pre = []
    for f in frames:
        rms = float(np.sqrt((f ** 2).mean()))
        floor = rms if floor is None else (min(rms, floor * 1.002) if not active else floor)
        floor = max(floor, 1e-4)
        loud = rms > max(min_level, floor * 3.0)
        if not active:
            pre = (pre + [f])[-int(PRE_ROLL * RATE / FRAME):]
            if loud:
                active, buf, quiet, too_long = True, pre[:], 0, False
            continue
        buf.append(f)
        quiet = 0 if loud else quiet + 1
        if len(buf) * FRAME > MAX_SOUND * RATE:
            too_long, buf = True, buf[-int(PRE_ROLL * RATE / FRAME):]
        if quiet * FRAME >= END_SILENCE * RATE:
            active, pre = False, []
            speech = (len(buf) - quiet) * FRAME / RATE
            if not too_long and speech >= MIN_SPEECH:
                yield np.concatenate(buf[: len(buf) - quiet + 3])
            elif too_long:
                yield None                    # a long sound: skipped
            floor = rms


def save_live(data, a, scores):
    day = Path(data) / "live" / time.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.wav"
    with wave.open(str(day / name), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
    with open(day / "live.jsonl", "a") as f:
        f.write(json.dumps({"file": name, "scores": {k: round(v, 3) for k, v in scores.items()}}) + "\n")
    cutoff = datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)
    for d in (Path(data) / "live").glob("????-??-??"):
        try:
            if datetime.date.fromisoformat(d.name) < cutoff:
                shutil.rmtree(d)
        except ValueError:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--model")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--on", action="append", default=[], metavar="PHRASE=COMMAND")
    ap.add_argument("--mic", default=os.environ.get("WAKE_MIC", "default"))
    ap.add_argument("--wav", help="read this 16 kHz mono file instead of the mic")
    ap.add_argument("--realtime", action="store_true", help="with --wav: play it at real speed")
    ap.add_argument("--min-level", type=float, default=0.004)
    ap.add_argument("--no-save-live", action="store_true")
    ap.add_argument("--json", action="store_true", help="print one JSON line per sound (for scripts)")
    a = ap.parse_args()
    import re
    kws = KWS(a.model or Path(a.data) / "model" / "model.npz")
    commands = {}
    for item in a.on:
        phrase, _, cmd = item.partition("=")
        commands[re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")] = cmd
    unknown = set(commands) - set(kws.labels)
    if unknown:
        sys.exit(f"--on names a phrase the model doesn't know: {', '.join(unknown)} (it knows {kws.labels[:-1]})")
    frames = frames_from_wav(a.wav, a.realtime) if a.wav else frames_from_mic(a.mic)
    if not a.json:
        print(f"listening ({'file ' + a.wav if a.wav else 'mic ' + a.mic}); phrases: "
              + ", ".join(l for l in kws.labels if l != "other") + f"; threshold {a.threshold}. Ctrl-C to stop.")
    try:
        for snd in sounds(frames, a.min_level):
            if snd is None:
                if a.json:
                    print(json.dumps({"skipped": "longer than 4 s"}))
                continue
            t = time.monotonic()
            scores = kws.utterance(snd)
            ms = (time.monotonic() - t) * 1000
            best = max(scores, key=scores.get)
            hit = scores[best] >= a.threshold
            if a.json:
                print(json.dumps({"seconds": round(len(snd) / RATE, 2), "scores": scores, "heard": best if hit else None,
                                  "ms": round(ms)}), flush=True)
            else:
                shown = "  ".join(f"{k} {v:.0%}" for k, v in scores.items())
                print(f"{time.strftime('%H:%M:%S')}  {len(snd) / RATE:.1f} s  {shown}" + (f"   -> {best}" if hit else ""), flush=True)
            if not a.no_save_live and not a.wav:
                save_live(a.data, snd, scores)
            if hit and best in commands:
                subprocess.run(commands[best], shell=True, env=dict(os.environ, WAKE_PHRASE=best,
                                                                    WAKE_SCORE=f"{scores[best]:.3f}"))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
