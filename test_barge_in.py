"""
Offline test for interrupting JARVIS (barge_in.py). No microphone,
speaker or Whisper: the mic plays scripted volume levels, a fake clock
moves with every chunk read, the speech job simulates playback (with
pause/resume) and transcriptions are scripted.

Run: venv/bin/python test_barge_in.py
"""

import os
import tempfile

os.environ.setdefault(
    "JARVIS_MEMORY_DB", os.path.join(tempfile.gettempdir(), "jarvis_test_unused.db")
)

import numpy as np  # noqa: E402

import barge_in  # noqa: E402

from barge_in import BargeIn, EchoGate, CHUNK_SECONDS, check_speech  # noqa: E402
from config import CHUNK_SIZE, MIN_VOLUME, BARGE_IN_MARGIN_DB  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class Clock:

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def chunk_at(db, tag=0):
    """CHUNK_SIZE int16 samples with this level (get_db scale)."""

    rms = 10 ** (db / 20)
    x = np.sin(np.arange(CHUNK_SIZE) * 0.3) * rms * np.sqrt(2)
    x[0] = tag  # makes chunks recognizable

    return np.clip(x, -32767, 32767).astype(np.int16).tobytes()


class FakeMic:
    """Gives one chunk per read and moves the clock by its length."""

    def __init__(self, clock, levels, after=30):

        self.clock = clock
        self.levels = list(levels)
        self.after = after
        self.connected = True
        self.reads = 0

    def read(self, timeout=None):

        self.reads += 1
        self.clock.t += CHUNK_SECONDS

        i = self.reads - 1
        db = self.levels[i] if i < len(self.levels) else self.after

        return chunk_at(db, tag=i % 30000)


def script(*parts):
    """("60", 1.0), ("85", 0.5) -> levels for that many seconds each."""

    levels = []

    for db, seconds in parts:
        levels += [db] * int(round(seconds / CHUNK_SECONDS))

    return levels


class FakeDone:

    def __init__(self, job):
        self.job = job

    def is_set(self):
        return self.job.update()


class FakeJob:
    """Plays sentences of `length` seconds each, following the clock."""

    def __init__(self, clock, sentences, length=1.0, delay=0.0):

        self.clock = clock
        self.sentences = list(sentences)
        self.length = length
        self.delay = delay
        self.position = 0.0
        self.last = clock()
        self.paused = False
        self.cancelled = False
        self.started = {}
        self.finished = {}
        self.done = FakeDone(self)
        self.calls = []
        self.interrupted_at = None

    def update(self):

        now = self.clock()

        if not self.paused and not self.cancelled:
            self.position += now - self.last

        self.last = now

        for i in range(len(self.sentences)):

            if self.position >= i * self.length:
                self.started.setdefault(i, now)

            if self.position >= (i + 1) * self.length:
                self.finished.setdefault(i, now)

        return self.cancelled or self.position >= len(self.sentences) * self.length

    def wait(self, timeout=None):

        self.clock.t += timeout or 0
        return self.update()

    @property
    def first_audio(self):
        self.update()
        return self.started.get(0)

    def audible_delay(self):
        return self.delay

    def pause(self):
        self.update()
        self.paused = True
        self.calls.append("pause")

    def resume(self):
        self.update()
        self.paused = False
        self.calls.append("resume")

    def cancel(self):
        self.update()
        self.cancelled = True
        self.calls.append("cancel")

    def spoken_text(self, at=None):
        return " ".join(
            s for i, s in enumerate(self.sentences)
            if i in self.finished and self.finished[i] + self.delay <= at
        )

    def recent_sentences(self, now=None):
        playing = [i for i in self.started]
        last = max(playing) if playing else 0
        return self.sentences[max(0, last - 1):last + 2]

    def sentence_starting(self, now, ignore):
        return any(
            s + self.delay <= now < s + self.delay + ignore
            for s in self.started.values()
        )


class FakeWhisper:
    """First call: the quick check. Later calls: the whole recording."""

    def __init__(self, quick, full=None):

        self.texts = [quick, full if full is not None else quick]
        self.audio = []

    def __call__(self, audio):

        self.audio.append(audio)

        return self.texts[min(len(self.audio) - 1, 1)]


SENTENCES = [
    "A robotic arm uses encoders in every joint.",
    "They measure the angle of each joint.",
    "From the angles it calculates where the hand is.",
]


def run(levels, quick="", full=None, threshold=70.0, enabled=True, length=1.0):

    clock = Clock()
    mic = FakeMic(clock, levels)
    whisper = FakeWhisper(quick, full)

    bi = BargeIn(mic, whisper, enabled=enabled, clock=clock)
    bi.threshold = threshold

    job = FakeJob(clock, SENTENCES, length=length)
    events = []

    result = bi.watch(
        job,
        abort_llm=lambda: events.append("abort_llm"),
        on_first_audio=lambda: events.append("first_audio"),
        on_listen=lambda: events.append("listen"),
    )

    return result, job, whisper, mic, events, bi


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_gate():

    gate = EchoGate(70)
    needed = gate.needed

    check("the trigger needs BARGE_IN_MIN_MS above the level",
          not any(gate.feed(80) for _ in range(needed - 1)) and gate.feed(80),
          f"{needed} chunks = {needed * CHUNK_SECONDS * 1000:.0f} ms")

    gate = EchoGate(70)
    fired = False
    for _ in range(needed - 1):
        gate.feed(80)
    gate.feed(60)
    for _ in range(needed - 1):
        fired |= gate.feed(80)
    check("a break below the level starts the count again", not fired)


def test_echo_below_threshold():

    result, job, whisper, mic, events, _ = run(script((66, 3.5)))

    check("echo below the threshold doesn't trigger",
          not result.interrupted and "pause" not in job.calls and not whisper.audio)
    check("the reply plays to the end", job.position >= 3.0 and "first_audio" in events)


def test_click():

    levels = script((60, 1.3)) + [95, 95, 95] + script((60, 2.0))
    result, job, whisper, _, _, _ = run(levels)

    check("a short click doesn't trigger",
          not result.interrupted and "pause" not in job.calls and not whisper.audio)


def test_real_speech():

    levels = script((60, 1.5), (85, 1.2), (30, 1.0))
    result, job, whisper, mic, events, _ = run(
        levels, quick="what time", full="What time is it?"
    )

    check("real speech pauses playback, then stops it",
          job.calls[:1] == ["pause"] and "cancel" in job.calls
          and "resume" not in job.calls, job.calls)
    check("real text returns the command",
          result.interrupted and result.command == "What time is it?", result)
    check("the LLM is stopped and the Arduino goes to LISTEN",
          "abort_llm" in events and "listen" in events)

    # The first loud chunk (index 70) is in what Whisper got.
    first_loud = chunk_at(85, tag=int(round(1.5 / CHUNK_SECONDS)))
    check("the recording includes the start of what was said (pre-roll)",
          first_loud in whisper.audio[-1])

    check("only sentences that finished playing count as spoken",
          result.spoken == SENTENCES[0], result.spoken)


def test_echo_text_resumes():

    levels = script((60, 1.3), (85, 0.6), (60, 3.0))
    result, job, whisper, _, _, bi = run(
        levels, quick="They measure the angle of each"
    )

    check("echo text (JARVIS's own words) resumes playback",
          job.calls == ["pause", "resume"] and not result.interrupted, job.calls)
    check("a false trigger is counted", result.false_triggers == 1)
    check("the reply still plays to the end", job.position >= 3.0)

    levels = script((60, 1.3), (85, 0.6), (60, 3.0))
    result, job, _, _, _, _ = run(levels, quick="Thank you.")
    check("a Whisper hallucination ('Thank you.') resumes playback",
          job.calls == ["pause", "resume"] and not result.interrupted)

    # 75 dB triggers (> 70); afterwards 72 dB doesn't (< 70 + 3).
    levels = script((60, 1.3), (75, 0.6), (60, 0.4), (72, 0.6), (60, 2.0))
    result, job, whisper, _, _, _ = run(levels, quick="the angle of each joint")
    check("after a false trigger the level goes up for the rest of the reply",
          result.false_triggers == 1 and job.calls == ["pause", "resume"],
          job.calls)


def test_stop_words():

    levels = script((60, 1.5), (85, 0.5), (30, 1.0))

    for said in ("Stop.", "wait", "Okay, that's enough.", "Jarvis, quiet please"):

        result, job, _, _, _, _ = run(levels, quick=said)

        check(f"{said!r} stops without a new command",
              result.interrupted and result.stopped and result.command is None
              and "cancel" in job.calls)

    result, _, _, _, _, _ = run(levels, quick="wait", full="Wait, what was the first one?")
    check("'wait, what was the first one?' is a new command, not just stop",
          not result.stopped and result.command == "Wait, what was the first one?")


def test_spoken_part():

    levels = script((60, 2.5), (85, 1.0), (30, 1.0))
    result, job, _, _, _, _ = run(levels, quick="hold on", full="Hold on, which joint?")

    check("the spoken part of an interrupted reply is the finished sentences",
          result.spoken == " ".join(SENTENCES[:2]), result.spoken)


def test_disabled():

    levels = script((60, 1.0), (90, 2.0))
    result, job, whisper, mic, events, _ = run(levels, quick="hello", enabled=False)

    check("barge-in disabled: the mic isn't read and nothing interrupts",
          mic.reads == 0 and not result.interrupted and job.position >= 3.0
          and not whisper.audio)
    check("barge-in disabled: the reply still reports its first audio",
          "first_audio" in events)

    clock = Clock()
    mic = FakeMic(clock, levels)
    mic.connected = False
    bi = BargeIn(mic, FakeWhisper("hello"), enabled=True, clock=clock)
    bi.threshold = 70
    job = FakeJob(clock, SENTENCES)
    result = bi.watch(job)
    check("mic switched off: no barge-in", mic.reads == 0 and not result.interrupted)


def test_sentence_start_ignored():

    # Loud for 0.18 s right when each sentence starts: Bluetooth burst.
    levels = []
    for _ in range(3):
        levels += script((90, 0.18), (60, 0.82))

    result, job, whisper, _, _, _ = run(levels, threshold=70)

    check("the start-up burst after each sentence starts is ignored",
          not result.interrupted and not whisper.audio)


def test_calibration():

    clock = Clock()
    mic = FakeMic(clock, script((50, 0.3), (68, 3.0)))

    class TTS:
        def say(self, text):
            return FakeJob(clock, ["All systems online, sir."], length=2.0)

    bi = BargeIn(mic, FakeWhisper(""), enabled=True, clock=clock)
    bi.threshold = None
    bi.calibrate(TTS(), "All systems online, sir.")

    check("calibration measures the echo and adds the margin",
          bi.echo_db is not None and abs(bi.echo_db - 68) < 1
          and abs(bi.threshold - (68 + BARGE_IN_MARGIN_DB)) < 1,
          f"echo {bi.echo_db:.1f} dB, threshold {bi.threshold:.1f} dB")

    # Not calibrated: learned from the first reply.
    result, job, _, _, _, bi = run(script((58, 3.5)), threshold=None)
    check("without calibration the first reply sets the level",
          bi.threshold is not None and abs(bi.threshold - max(MIN_VOLUME, 58 + BARGE_IN_MARGIN_DB)) < 1,
          f"threshold {bi.threshold}")


def test_check_speech():

    heard = SENTENCES[:2]

    check("empty text is not the user", check_speech("", heard)[0] is False)
    check("JARVIS's own words are echo",
          check_speech("uses encoders in every joint", heard)[0] is False)
    check("different words are the user",
          check_speech("what's the weather tomorrow", heard)[0] is True)
    check("'stop' counts even if JARVIS said a similar word",
          check_speech("stop", ["The arm will stop moving."])[0] is True)


def main():

    for test in (
        test_gate,
        test_echo_below_threshold,
        test_click,
        test_real_speech,
        test_echo_text_resumes,
        test_stop_words,
        test_spoken_part,
        test_disabled,
        test_sentence_start_ignored,
        test_calibration,
        test_check_speech,
    ):
        print(f"\n-- {test.__name__}")
        test()

    print(f"\n{sum(results)}/{len(results)} checks passed")

    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
