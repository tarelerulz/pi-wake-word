#!/usr/bin/env python3
"""Tests for pi-wake-word that need no microphone and no real voice: synthetic sounds stand in for
phrases (a rising and a falling whistle). Run:  python3 tests/test_wake.py   (PyTorch needed for the
training tests; they are skipped without it). ~1-2 min on a Pi 400."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import kws      # noqa: E402
import listen   # noqa: E402
import record   # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

RATE = kws.RATE
rng = np.random.default_rng(0)


def sweep(up, seconds=0.9, jitter=0.0):
    t = np.arange(int(RATE * seconds)) / RATE
    f0, f1 = (500, 2500) if up else (2500, 500)
    f0 *= 1 + jitter; f1 *= 1 + jitter
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * seconds))
    env = np.minimum(1, np.minimum(t, t[::-1]) * 20)
    return (0.3 * np.sin(phase) * env).astype(np.float32)


def write(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def take(core, total=2.5):
    a = (rng.standard_normal(int(RATE * total)) * 0.002).astype(np.float32)
    off = int(rng.uniform(0.3, total - len(core) / RATE - 0.2) * RATE)
    a[off:off + len(core)] += core
    return a


def make_data(d):
    d.mkdir(parents=True, exist_ok=True)
    (d / "phrases.json").write_text(json.dumps(["up sweep", "down sweep"]))
    for i in range(20):
        write(d / "up_sweep" / f"u{i}.wav", take(sweep(True, jitter=rng.uniform(-.1, .1))))
        write(d / "down_sweep" / f"d{i}.wav", take(sweep(False, jitter=rng.uniform(-.1, .1))))
    for i in range(10):                                   # near-misses: half a sweep
        write(d / "near_miss" / f"n{i}.wav", take(sweep(bool(i % 2), seconds=0.4)))
    noise = []
    for _ in range(30):                                   # "other": random tones and noise
        f = rng.uniform(200, 3000)
        t = np.arange(RATE) / RATE
        noise.append(0.1 * np.sin(2 * np.pi * f * t) * rng.uniform(0, 1) + rng.standard_normal(RATE) * 0.02)
    write(d / "other" / "talk.wav", np.concatenate(noise).astype(np.float32))
    write(d / "background" / "room.wav", (rng.standard_normal(RATE * 10) * 0.003).astype(np.float32))


class Record(unittest.TestCase):
    def test_near_misses(self):
        near = record.near_misses(["start dictation"])
        self.assertIn("start", near)
        self.assertIn("dictation", near)
        self.assertNotIn("start dictation", [n.lower() for n in near])
        self.assertTrue(any(n.startswith("start ") for n in near))

    def test_phrases_are_remembered(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(record.load_phrases(d, ["Start dictation"]), ["Start dictation"])
            self.assertEqual(record.load_phrases(d, ["stop dictation", "Start dictation"]),
                             ["Start dictation", "stop dictation"])
            self.assertEqual(record.load_phrases(d, []), ["Start dictation", "stop dictation"])
        self.assertEqual(record.slug("Start Dictation!"), "start_dictation")


class VoiceDetector(unittest.TestCase):
    def test_cuts_sounds_and_skips_long_ones(self):
        quiet = lambda s: (rng.standard_normal(int(RATE * s)) * 0.001).astype(np.float32)
        a = np.concatenate([quiet(1), sweep(True), quiet(1), sweep(False, 0.6), quiet(1),
                            np.tile(sweep(True), 7), quiet(1.5)])
        frames = [a[i:i + listen.FRAME] for i in range(0, len(a) - listen.FRAME + 1, listen.FRAME)]
        out = list(listen.sounds(frames))
        self.assertEqual(len(out), 3, [None if o is None else len(o) / RATE for o in out])
        self.assertAlmostEqual(len(out[0]) / RATE, 0.9 + listen.PRE_ROLL, delta=0.25)
        self.assertAlmostEqual(len(out[1]) / RATE, 0.6 + listen.PRE_ROLL, delta=0.25)
        self.assertIsNone(out[2])                         # 6.3 s: longer than MAX_SOUND


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TrainEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name) / "data"
        make_data(cls.d)
        cls.r = subprocess.run([sys.executable, str(REPO / "train.py"), "--data", str(cls.d), "--epochs", "4",
                                "--steps", "8", "--channels", "16", "--threads", "3"],
                               capture_output=True, text=True, timeout=1200)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_train_writes_model_and_results(self):
        self.assertEqual(self.r.returncode, 0, self.r.stdout + self.r.stderr)
        for f in ("model.pt", "model.npz", "results.json"):
            self.assertTrue((self.d / "model" / f).exists(), f)
        res = json.loads((self.d / "model" / "results.json").read_text())
        self.assertEqual(res["labels"], ["up_sweep", "down_sweep", "other"])
        self.assertEqual(set(res["heard"]), {"up_sweep", "down_sweep"})
        self.assertIn("false triggers per hour", self.r.stdout)

    def test_numpy_runner_matches_pytorch(self):
        import torch
        sys.path.insert(0, str(REPO))
        import train
        res = json.loads((self.d / "model" / "results.json").read_text())
        m = train.Model(len(res["labels"]), 16)
        m.load_state_dict(torch.load(self.d / "model" / "model.pt")); m.eval()
        k = kws.KWS(self.d / "model" / "model.npz")
        ws = kws.windows(take(sweep(True)))
        with torch.no_grad():
            pt = torch.softmax(m(train.features(ws)), 1).numpy()
        self.assertLess(float(np.abs(pt - k.probs(ws)).max()), 1e-4)

    def test_listen_reads_a_file(self):
        f = Path(self.tmp.name) / "stream.wav"
        q = lambda s: (rng.standard_normal(int(RATE * s)) * 0.001).astype(np.float32)
        write(f, np.concatenate([q(1), sweep(True), q(1.2), sweep(False), q(1.2)]))
        r = subprocess.run([sys.executable, str(REPO / "listen.py"), "--data", str(self.d), "--wav", str(f), "--json"],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        self.assertEqual(len(lines), 2, r.stdout)
        self.assertEqual(set(lines[0]["scores"]), {"up_sweep", "down_sweep"})
        self.assertFalse((self.d / "live").exists())      # --wav runs never save "live" sounds

    def test_finetune_runs(self):
        live = self.d / "live_confirmed" / "up_sweep"
        for i in range(4):
            write(live / f"l{i}.wav", take(sweep(True, jitter=0.05), total=1.5))
        r = subprocess.run([sys.executable, str(REPO / "train.py"), "--data", str(self.d), "--finetune",
                            "--epochs", "2", "--steps", "4", "--channels", "16"],
                           capture_output=True, text=True, timeout=1200)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("fine-tuning from", r.stdout)
        self.assertIn("live tries", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=1)
