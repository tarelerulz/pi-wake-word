# pi-wake-word

Train a tiny wake-word model on **your own voice**, on a Raspberry Pi or any Linux computer, and use it
to run a command when you say a phrase — "start dictation", "lights on", anything.

The model is a few thousand numbers. It knows one voice, one microphone and one room, which is why
about a hundred recordings of you are enough: no cloud, no account, no other people's voices.

Built on a Raspberry Pi 400 (4 × Cortex-A72, no GPU help) to replace an always-on listener that ran full
speech recognition on everything it heard. Real numbers from that machine are at the bottom.

## What you need

- Linux with a microphone, and `arecord` / `aplay` (package `alsa-utils`)
- Python 3 with `numpy`
- PyTorch (CPU) for training only. Using a trained model needs just numpy.

## The order that worked

This is exactly how the first model was made, mistakes included. Do the same:

1. `./record.py --phrase "..." --short` — a quick first session (15 takes of each phrase).
2. `python3 train.py` — it will look fine on its own training data and **miss new takes**. That's
   expected: 15 takes is too few. Don't tune it; record more.
3. `./record.py` — the full session (40 of each phrase, 30 near-misses), then
   `./record.py --background-only` if the room-sound step was skipped. A quiet room is fine.
4. `./record.py --talk 10` and/or `--negatives` with any other audio heard in the room.
5. `python3 train.py` again — now it should hear most new takes with no false triggers.
6. `./listen.py` and say your phrases the normal way. **It will probably need several tries** — the
   live voice is different from the recorded takes.
7. `./confirm.py`, then `python3 train.py --finetune` — after this it should usually hear you the first
   time. Use the threshold the test table suggests (0.8 worked on the Pi 400).
8. Keep `listen.py` saving, and every week or so repeat step 7 with whatever it collected.

## The steps in detail

**1. Record your phrases** (about 15 minutes; can be split over several sessions)

```sh
./record.py --phrase "start dictation" --phrase "stop dictation"   # first time: name your phrases
./record.py                                                        # 40 takes of each, 30 near-misses, 60 s of room sound
```

Each take shows the phrase and how to say it (*normal*, *quietly*, *fast*, *turned away*…), beeps and
records 2.5 s. Near-misses are things that sound a bit like your phrases ("start", "dictation", "start
the station"); the model learns to ignore them. `--short` does a quick 15-take session, `--count` shows
what you have, `--mic` picks a microphone (`arecord -L` lists them).

**2. Record yourself talking normally** (10 minutes; the more the better)

```sh
./record.py --talk 10
```

Read something aloud, describe your day. This teaches the model what *not* to react to. You can also add
any other audio you have (podcasts, TV, the speech from your other programs) with `--negatives DIR` in
the next step. Anything that will be heard in the room while the listener runs is worth adding — for
example a text-to-speech voice that reads things to you.

**3. Train** (20–40 minutes on a Pi 400)

```sh
python3 train.py                       # or: python3 train.py --negatives ~/more-audio
```

At the end it tests itself on recordings it never trained on and prints, for several thresholds, how
many of your phrases it heard, how many near-misses fired, and how many false triggers per hour of
other sound. Pick the lowest threshold with no false triggers.

**4. Listen**

```sh
./listen.py                                                           # just show the scores
./listen.py --threshold 0.8 --on "start dictation=my-dictation-start" --on "stop dictation=my-dictation-stop"
```

For every short sound it prints how sure it was for each phrase, and runs your command when a phrase
reaches the threshold (`WAKE_PHRASE` and `WAKE_SCORE` are set for the command).

**5. Teach it your live voice — the step that matters most**

Say your phrases normally for a while with `listen.py` running. It saves each short sound (kept 7
days). Then:

```sh
./confirm.py                  # plays each saved sound: press 1, 2... for which phrase it was, n for none
python3 train.py --finetune   # ~15 minutes; continues from your model
```

**Why this step:** recordings made with `record.py` are cut differently from what a live listener
hears (a live voice detector clips the start of words, and you speak differently when you just *say*
it). On the Pi 400 the model scored 95%+ on recorded takes it had never seen, but only **5–64% on real
live tries**: it took 9 tries to start once. Fine-tuning on just **6 confirmed live tries** moved new
live tries to **95–100%**. Repeat steps 5 now and then; each round only takes a fine-tune.

## Files

| file | job |
|---|---|
| `record.py` | record phrases, near-misses, room sound, normal talking |
| `train.py` | train / fine-tune and test; writes `data/model/model.pt`, `model.npz`, `results.json` |
| `kws.py` | run a model with plain numpy (`KWS("data/model/model.npz").utterance(samples)`) |
| `listen.py` | microphone → simple voice detector → model → your command; saves live sounds |
| `confirm.py` | sort saved live sounds into "my phrase" / "not my phrase" |
| `tests/test_wake.py` | tests with synthetic sounds (no microphone needed) |

Everything you record goes to `data/` (`data/<phrase>/`, `near_miss/`, `other/`, `background/`,
`live/`, `live_confirmed/`, `model/`). **`data/` is your voice: it is in `.gitignore`, keep it private.**

## How it works

- 1.5 s of sound → 40 mel bands × 148 time steps (25 ms frames every 10 ms), normalised.
- A depthwise-separable CNN (64 channels, ~15,000 weights for two phrases) with one output per phrase
  plus "something else".
- While listening, a loudness-based voice detector cuts out each sound (≤ 4 s; longer ones are skipped,
  since wake phrases are short). 1.5 s windows slide over it every 100 ms; a phrase counts when its
  probability passes the threshold in 2 windows in a row.
- Training examples are made fresh each round from your recordings: shifted in time, 0.9–1.1× speed,
  0.5–2× volume, other sound mixed in at 3–25 dB, word starts clipped, half-phrases ("start" alone) as
  "something else", and SpecAugment (blanked time and frequency stripes). Confirmed live tries make up a
  third of each phrase's examples.

## What to expect (Raspberry Pi 400, two phrases)

Measured with the hand-built version this kit was made from, on recordings held out of training:

| | |
|---|---|
| recordings | 55 takes of each phrase, 40 near-misses, 3 × 60 s room sound, ~15 min of other speech |
| model | 15,683 weights; training 40 min, fine-tuning 12 min (3 cores) |
| at threshold 0.8 | 8/11 and 7/11 held-out recorded takes; **every held-out live try (3/3) and real "stop" (5/5)**; 0 false triggers in 12.8 min of other speech |
| live, after fine-tuning | started on the first try at 95% sure; deciding took 0.23 s (full speech recognition took 0.7–0.8 s) |

Lessons from getting there:

1. **15 takes per phrase is not enough** — the first model learned those exact recordings (99.5%
   training accuracy, 0 of 6 new takes heard). 40–55 takes plus a few other voices fixed it.
2. **Count false triggers on real speech, not just accuracy.** A model that never fires scores zero
   false triggers. The other way round, one "false trigger" turned out to be a real "stop dictation"
   that another program had misspelled as "STOT TICTATION" — check what triggered before tuning.
3. **Near-misses matter.** "stop" alone and "stop and listen" fired as "stop dictation" until
   near-misses (recorded, and spoken by text-to-speech voices) were added.
4. **Live tries matter most** (step 5).

## Tests

```sh
python3 tests/test_wake.py       # ~1 minute; training tests are skipped without PyTorch
```

## Licence

MIT

## Related projects

More from [tarelerulz](https://github.com/tarelerulz) (offline speech and AI on the Raspberry Pi 400):

- [oido](https://github.com/tarelerulz/oido): offline speech-to-text for the Raspberry Pi 400 and Android phones
- [oido-dictate-deb](https://github.com/tarelerulz/oido-dictate-deb): Debian packages for oido dictation on Raspberry Pi OS
- [pi400-ai-notes](https://github.com/tarelerulz/pi400-ai-notes): measured results for local speech, text-to-speech and LLMs on a Pi 400
- [pi-code](https://github.com/tarelerulz/pi-code): small dependency-free agent CLI for a local llama.cpp server
