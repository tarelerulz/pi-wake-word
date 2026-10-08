"""kws.py — run a trained wake-word model with plain numpy (no PyTorch needed).

    from kws import KWS
    k = KWS("data/model/model.npz")
    k.utterance(samples)   # float32, 16 kHz, -1..1  ->  {"start_dictation": 0.97, ...}

Each value is the best probability that the phrase was said, held for 2 windows in a row
(windows are 1.5 s long and slide every 100 ms).  Also the shared audio code for train.py.
"""
import numpy as np

RATE, WIN = 16000, 24000                      # 1.5 s windows
N_FFT, FRAME, HOP, MELS = 512, 400, 160, 40   # 25 ms frames every 10 ms, 40 mel bands


def _mel_filters():
    def hz2mel(h): return 2595 * np.log10(1 + h / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(20), hz2mel(7600), MELS + 2))
    bins = np.floor((N_FFT + 1) * pts / RATE).astype(int)
    fb = np.zeros((MELS, N_FFT // 2 + 1), np.float32)
    for m in range(1, MELS + 1):
        lo, c, hi = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, lo:c] = (np.arange(lo, c) - lo) / max(c - lo, 1)
        fb[m - 1, c:hi] = (hi - np.arange(c, hi)) / max(hi - c, 1)
    return fb


_FB, _HANN = _mel_filters(), np.hanning(FRAME).astype(np.float32)


def logmel(a):
    """(frames, 40) log-mel spectrogram of a 16 kHz signal."""
    n = 1 + (len(a) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(a[idx] * _HANN, N_FFT)) ** 2
    return np.log(spec @ _FB.T + 1e-6).astype(np.float32)


def features(windows):
    """(N, 1, 40, 148) normalised features for N 1.5 s windows (numpy)."""
    f = np.stack([logmel(x).T for x in windows])
    f = (f - f.mean(axis=(1, 2), keepdims=True)) / (f.std(axis=(1, 2), keepdims=True) + 1e-5)
    return f[:, None].astype(np.float32)


def windows(a):
    """1.5 s windows every 100 ms, with 0.5 s of silence added at both ends."""
    a = np.concatenate([np.zeros(RATE // 2, np.float32), np.asarray(a, np.float32), np.zeros(RATE // 2, np.float32)])
    return [a[s:s + WIN] for s in range(0, max(1, len(a) - WIN + 1), RATE // 10)]


def _conv(x, w, b, stride, groups):
    """x (B, C, H, W); 3x3 (padding 1) or 1x1 convolution, like PyTorch's Conv2d."""
    B, C, H, W = x.shape
    O, _, k, _ = w.shape
    if k == 1:
        y = np.einsum("oc,bchw->bohw", w[:, :, 0, 0], x)
    else:
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        Ho, Wo = (H - 1) // stride + 1, (W - 1) // stride + 1
        y = np.zeros((B, O, Ho, Wo), np.float32)
        for i in range(3):
            for j in range(3):
                patch = xp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride]
                if groups == 1:
                    y += np.einsum("oc,bchw->bohw", w[:, :, i, j], patch)
                else:                                   # depthwise
                    y += w[None, :, 0, i, j, None, None] * patch
    return y + b[None, :, None, None]


class KWS:
    def __init__(self, path):
        z = np.load(path)
        self.labels = [str(s) for s in z["labels"]]    # phrase labels, then "other"
        self.layers = [(z[f"w{n}"], z[f"b{n}"], int(z[f"kind{n}"]), int(z[f"stride{n}"]))
                       for n in range(int(z["n_layers"]))]
        self.head_w, self.head_b = z["head_w"], z["head_b"]

    def probs(self, wins):
        """(N, classes) probabilities for N 1.5 s windows."""
        x = features(wins)
        for w, b, kind, stride in self.layers:
            x = np.maximum(_conv(x, w, b, stride, groups=x.shape[1] if kind == 1 else 1), 0)
        x = x.mean(axis=(2, 3)) @ self.head_w.T + self.head_b
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def utterance(self, a):
        """{phrase label: probability} for one short sound (best value held 2 windows in a row)."""
        p = self.probs(windows(a))
        held = np.minimum(p[:-1], p[1:]) if len(p) > 1 else p
        return {lab: float(held[:, i].max()) for i, lab in enumerate(self.labels) if lab != "other"}
