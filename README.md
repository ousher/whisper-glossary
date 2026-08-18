# whisper-glossary

**Whisper mangles your names. This fixes it, and it costs nothing.**

If you dictate in English you may never have noticed the problem. If you dictate
in Czech, German, Polish, Hungarian — anything Whisper saw less of — you know it
well: the sentences come out fine, and then every proper noun, product name and
acronym comes out as a plausible-sounding word that is not what you said.

No training. No fine-tuning. No API. Two small stages and one file you maintain.

---

## The problem, concretely

You say a colleague's surname. Whisper writes a common word that sounds like it.
You say a product name. It writes something that exists. You correct it by hand,
every time, forever — and the corrections never accumulate anywhere.

This is not a bug in Whisper. **It is decoding under a language model**: when the
audio is ambiguous, the likeliest word wins, and in a language with less training
data the likeliest word is more often wrong. Your vocabulary is unlikely by
definition; that is what makes it yours.

---

## The fix, in two stages

```
BEFORE   glossary → initial_prompt        biases the decoder while it decodes
AFTER    correction map → whole-word      fixes what the bias did not catch
```

**Stage 1 is probabilistic.** Whisper accepts an `initial_prompt` and conditions
on it. Hand it your vocabulary and the ambiguous cases start landing on your
words instead of the generic ones. This is free — no extra pass, no extra time.

**Stage 2 is deterministic.** Some mis-hearings survive the bias and survive it
*consistently* — the same wrong word, every time. A `\b`-bounded replacement map
kills those outright. Ours has entries that stage 1 never fixed in two months.

Neither stage trains anything. Both are just text.

---

## Use it

```bash
pip install faster-whisper
```

```python
from stt import transcribe

text = transcribe("meeting.wav", language="cs")   # or "de", or None to auto-detect
```

`glossary.txt` and `corrections.json` sit next to `stt.py` and are picked up
automatically. Start from `examples/` and replace with your own.

**Auto-detect is what you want if you code-switch mid-sentence** — the "Denglisch"
and Czech-English mix that every technical meeting in Europe actually sounds like.
Pass `language=None` and Whisper handles it.

---

## 🔴 Build the glossary from your own transcripts, do not write it by hand

This is the part that matters, and we learned it the expensive way.

Our glossary started as a constant in the source. Two months later it named
**none of the people actually being spoken about** — while the transcripts
sitting next to it named them hundreds of times. A glossary describes a moving
target. A constant cannot.

```bash
python build_glossary.py transcripts.jsonl --lang cs --counts > glossary.txt
```

It reads one JSON object per line with a `text` field (plain text, one utterance
per line, also works), finds terms that **recur** and **look like names or
jargon** — capitalised mid-sentence, ALLCAPS, CamelCase — and proposes them.

Frequency alone is useless: the commonest words are the ones Whisper already
gets right.

**It proposes. You decide.** Everything in that file biases every future
transcript, so a wrong entry does active harm rather than nothing.

Re-run it every few months. That is the whole loop: transcripts teach the
glossary, the glossary improves the transcripts.

### 🔴 It finds your mis-hearings too, and that was not the plan

Run over ~1,900 of our own transcripts, it returned this among the candidates:

```
  21  EFS            ← the actual acronym
  16  IFS            ← the same acronym, misheard, 16 times
```

Two lines apart in the output. **A consistent mis-hearing recurs exactly like a
real term does**, so the same frequency filter surfaces both — and seeing them
adjacent is what makes them obvious. We had been correcting that one by hand for
weeks without noticing it had a pattern.

The second line is not a glossary entry. It is a `corrections.json` entry, and
the builder handed it over for free:

```json
{ "IFS": "EFS" }
```

So read the candidate list twice: once for **what you say**, once for **what
Whisper hears instead**. The second pass is where stage 2 comes from.

---

## 🔴 The Windows CUDA thing that costs people an evening

If you are on Windows with the `nvidia-*-cu12` pip wheels you will hit:

```
Could not load cudnn_ops64_9.dll
Library cublas64_12.dll is not found or cannot be loaded
```

…even though the wheels are clearly installed. They put their DLLs in
`site-packages/nvidia/<lib>/bin`, where CTranslate2 does not look.

`os.add_dll_directory()` alone is **not enough**. CTranslate2 lazy-loads
`cublas64_12.dll`, whose *transitive* dependencies (cublasLt, nvrtc) resolve
through the default search order and ignore the added directory. **You have to
prepend to `PATH` as well.**

`stt.py` does both on import and no-ops off Windows. If you are not using
`stt.py`, this is the whole fix — call it before you import `faster_whisper`:

```python
import os, importlib.util
from pathlib import Path

def add_cuda_dlls():
    if os.name != "nt":
        return
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
        spec = importlib.util.find_spec(pkg)
        if not spec or not spec.submodule_search_locations:
            continue
        binp = Path(list(spec.submodule_search_locations)[0]) / "bin"
        if not binp.is_dir():
            continue
        d = str(binp)
        try:
            os.add_dll_directory(d)      # necessary
        except OSError:
            pass
        if d not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]   # and sufficient

add_cuda_dlls()
from faster_whisper import WhisperModel      # now this loads
```

**Order matters.** Call it before the import, not after — CTranslate2 resolves
the DLLs at load time and will not retry.

---

## What this needs, honestly

```
model     large-v3-turbo — near-large quality, low latency
GPU       ~2 GB VRAM at float16. Runs on a mid-range card.
CPU       works with compute_type="int8" — noticeably slower.
          Measure it on your box before you promise anyone a number.
```

**This is not a "runs on anything" tool.** It wants a GPU. A smaller model
(`small`, `medium`) drops the requirement further and the glossary trick still
helps — arguably it helps *more*, because a smaller model guesses more.

---

## What this does not do

- **It is not a dictation app.** No hotkey, no tray icon, no audio capture.
  It is the transcription layer you put underneath one.
- **It does not fix bad audio.** A glossary cannot recover what the microphone
  did not hear.
- **It does not do speaker diarisation**, timestamps beyond what faster-whisper
  returns, or punctuation repair.
- **It will not fix a term it has never seen.** Both stages are fed by you.

---

## Why this exists

Built for an agent that is dictated to all day in a Czech-English mix, where
proper nouns matter because they are people. Roughly 1,900 dictations in, the
two-stage approach is the thing that made the transcripts usable as memory
rather than as something to re-read and correct.

The mechanism is here. The vocabulary is yours — that part cannot be shared and
should not be.

MIT.
