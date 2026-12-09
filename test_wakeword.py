"""
Offline test for wake word matching and the Whisper noise filter.
No microphone, camera, GPU or Ollama needed.

    venv/bin/python test_wakeword.py
"""

from config import WAKEWORD_ALIASES
from intent import split_wakeword

# (text, expected found, expected rest). rest=None means "don't check".
CASES = []

for alias in WAKEWORD_ALIASES:
    CASES.append((alias, True, ""))
    CASES.append((f"{alias} what time is it", True, "what time is it"))

CASES += [
    # Normal use
    ("Jarvis, what time is it", True, "what time is it"),
    ("Jarvis.", True, ""),
    ("jarvis", True, ""),
    ("hey jarvis what do you see", True, "what do you see"),
    ("hey, Jarvis, what do you see?", True, "what do you see?"),
    ("ok jarvis", True, ""),
    ("ok javis", True, ""),
    ("okay jarvis always listen", True, "always listen"),
    ("um hey jarvis set a timer for 5 minutes", True,
     "set a timer for 5 minutes"),

    # Near misses Whisper might produce
    ("jarvus what time is it", True, "what time is it"),
    ("jarves", True, ""),
    ("garvis", True, ""),
    ("harvis", True, ""),
    ("jarviz", True, ""),
    ("jar vis what time is it", True, "what time is it"),
    ("hey jar vis", True, ""),

    # Ordinary words must not wake it
    ("service", False, None),
    ("the service was slow", False, None),
    ("nervous", False, None),
    ("i am nervous", False, None),
    ("harvest", False, None),
    ("harvest time", False, None),
    ("chargers", False, None),
    ("where are the chargers", False, None),
    ("Paris", False, None),
    ("paris is nice", False, None),
    ("art is", False, None),
    ("art is fun", False, None),
    ("jars", False, None),
    ("davis", False, None),
    ("mavis", False, None),
    ("hey there", False, None),
    ("what time is it", False, None),

    # Wake word not at the start doesn't count
    ("i told jarvis to stop", False, None),
    ("what time is it jarvis", False, None),

    # Empty / junk
    ("", False, ""),
    ("   ", False, None),
    ("...", False, None),
]


def check_wakeword():

    failures = 0

    for text, want_found, want_rest in CASES:

        found, rest = split_wakeword(text)

        ok = found == want_found and (want_rest is None or rest == want_rest)

        if not ok:
            failures += 1

        label = "PASS" if ok else "FAIL"

        print(f"[{label}] {text!r:45} -> found={found}, rest={rest!r}")

    return failures


# (description, segments, expected text) for the Whisper noise filter.
SEGMENT_CASES = [
    (
        "clear speech kept",
        [{"text": " Jarvis, what time is it?",
          "no_speech_prob": 0.02, "avg_logprob": -0.25}],
        "Jarvis, what time is it?",
    ),
    (
        "prompt word on silence dropped",
        [{"text": " Jarvis.",
          "no_speech_prob": 0.85, "avg_logprob": -0.40}],
        "",
    ),
    (
        "garbled low confidence dropped",
        [{"text": " Jarvis.",
          "no_speech_prob": 0.30, "avg_logprob": -1.60}],
        "",
    ),
    (
        "only the noisy segment dropped",
        [{"text": " Jarvis,", "no_speech_prob": 0.05, "avg_logprob": -0.3},
         {"text": " you", "no_speech_prob": 0.90, "avg_logprob": -1.2}],
        "Jarvis,",
    ),
]


def check_noise_filter():

    try:
        from audio_input import speech_text
    except (ImportError, OSError):
        # speech_text() doesn't use Whisper itself; stub it so this
        # runs on machines where torch/whisper can't load.
        import sys
        import types

        sys.modules.pop("audio_input", None)
        sys.modules["whisper"] = types.ModuleType("whisper")

        try:
            from audio_input import speech_text
        except (ImportError, OSError) as error:
            print(f"[SKIP] noise filter: can't import audio_input ({error})")
            return 0

    failures = 0

    for name, segments, want in SEGMENT_CASES:

        text = " ".join(s["text"] for s in segments)

        got = speech_text({"text": text, "segments": segments})

        ok = got == want

        if not ok:
            failures += 1

        label = "PASS" if ok else "FAIL"

        print(f"[{label}] {name:32} -> {got!r}")

    no_segments = speech_text({"text": " hello ", "segments": []})

    ok = no_segments == "hello"

    if not ok:
        failures += 1

    print(f"[{'PASS' if ok else 'FAIL'}] {'no segment info kept':32} "
          f"-> {no_segments!r}")

    return failures


if __name__ == "__main__":

    total = check_wakeword()

    print()

    total += check_noise_filter()

    print(f"\n{total} failure(s)")

    raise SystemExit(1 if total else 0)
