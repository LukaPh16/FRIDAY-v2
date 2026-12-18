"""
Interrupting JARVIS by talking while it speaks ("barge-in").

While a reply plays, the mic keeps being read, but only its volume is
checked. The mic also hears JARVIS's own voice from the speaker, so:

1. The trigger level is JARVIS's measured echo level plus a margin
   (calibrated at startup, or BARGE_IN_DB).
2. The level must stay above it for BARGE_IN_MIN_MS; the first
   BARGE_IN_IGNORE_START_MS after each sentence becomes audible are
   ignored (Bluetooth start-up burst).
3. On a trigger playback is paused (the queue is kept), about a second
   is transcribed with Whisper, and:
     - nothing, a Whisper hallucination ("thank you") or mostly the
       words JARVIS was just saying = echo: playback resumes and the
       level goes up a little for the rest of the reply;
     - anything else = the user: playback stops for good, the LLM
       stops generating, and the recording continues until silence.
       Only "stop"/"wait"/... = go quiet; otherwise it's the next
       command.

Nothing here touches hardware directly; the mic, the speech job and
the transcription are passed in, so test_barge_in.py can fake them.
"""

import math
import threading
import time

from collections import deque

import numpy as np

from audio_input import get_db, record_until_silence
from config import (
    NAME,
    RATE,
    CHUNK_SIZE,
    MIN_VOLUME,
    BARGE_IN_ENABLED,
    BARGE_IN_CALIBRATE,
    BARGE_IN_MARGIN_DB,
    BARGE_IN_DB,
    BARGE_IN_GUESS_DB,
    BARGE_IN_MIN_MS,
    BARGE_IN_IGNORE_START_MS,
    BARGE_IN_VERIFY_SECONDS,
    BARGE_IN_FALSE_TRIGGER_RAISE_DB,
    BARGE_IN_ECHO_WORD_SHARE,
)
from intent import normalize, words_match, is_stop_request
from ui import show_mic_level

CHUNK_SECONDS = CHUNK_SIZE / RATE

# Audio kept from before the trigger, so the first word isn't cut off.
PREROLL_SECONDS = 0.35

# Whisper's usual inventions for noise and short sounds.
HALLUCINATIONS = {
    "", "you", "thank you", "thanks", "thank you very much",
    "thanks for watching", "thank you for watching", "bye", "bye bye",
    "oh", "uh", "um", "hmm", "mm", "mhm", "ah", "so", "the", "a", "i",
    "subtitles by the amara org community", "please subscribe",
    "music", "applause", "laughter", "silence", "jarvis",
}


def is_hallucination(text):

    return normalize(text) in HALLUCINATIONS


def echo_share(text, sentences):
    """Share (0-1) of text's words that JARVIS was just saying."""

    words = normalize(text).split()

    if not words:
        return 0.0

    said = set(normalize(" ".join(sentences)).split())

    if not said:
        return 0.0

    found = sum(
        1 for word in words
        if word in said or any(words_match(word, s) for s in said)
    )

    return found / len(words)


def is_echo(text, sentences):

    return echo_share(text, sentences) >= BARGE_IN_ECHO_WORD_SHARE


def check_speech(text, sentences):
    """
    Whether the quick transcription is really the user.
    Returns (is_user, reason).
    """

    if is_hallucination(text):
        return False, "no real words"

    # "stop" counts even if JARVIS happened to say "stop".
    if is_stop_request(text):
        return True, "stop words"

    if is_echo(text, sentences):
        return False, f"echo ({echo_share(text, sentences):.0%} of my words)"

    return True, "speech"


def threshold_from_levels(levels, margin=BARGE_IN_MARGIN_DB):
    """(echo level, trigger level) from mic levels heard while JARVIS spoke."""

    echo = float(np.percentile(levels, 95))

    return echo, max(float(MIN_VOLUME), echo + margin)


class EchoGate:
    """
    The cheap part: only volume. True once the level has been above
    the threshold for BARGE_IN_MIN_MS without a break.
    """

    def __init__(self, threshold, min_ms=BARGE_IN_MIN_MS):

        self.base = threshold
        self.threshold = threshold
        self.needed = max(1, math.ceil(min_ms / 1000 / CHUNK_SECONDS))
        self.run = 0

    def feed(self, db, ignore=False):

        if ignore or db <= self.threshold:
            self.run = 0
            return False

        self.run += 1

        return self.run >= self.needed

    def raise_level(self, db=BARGE_IN_FALSE_TRIGGER_RAISE_DB):

        self.threshold += db
        self.run = 0


class Result:
    """What happened while a reply was played."""

    def __init__(self):

        # The user talked over JARVIS (real speech, not echo).
        self.interrupted = False

        # What the user said (the next command), or None.
        self.command = None

        # The user only said "stop"/"wait"/...: go quiet, no answer.
        self.stopped = False

        # The sentences that finished playing before the interruption.
        self.spoken = None

        # Everything the user said when interrupting.
        self.heard = None

        self.false_triggers = 0

    def __repr__(self):

        return (
            f"Result(interrupted={self.interrupted}, command={self.command!r}, "
            f"stopped={self.stopped}, spoken={self.spoken!r}, "
            f"false_triggers={self.false_triggers})"
        )


class BargeIn:

    def __init__(
        self, mic, transcribe_fn, enabled=BARGE_IN_ENABLED,
        clock=time.monotonic
    ):
        self.mic = mic
        self.transcribe = transcribe_fn
        self.enabled = enabled
        self.clock = clock

        self.echo_db = None
        self.threshold = BARGE_IN_DB

        if self.threshold is not None:
            print(f"[{NAME}] Barge-in: fixed trigger level {self.threshold:.1f} dB.")

    def can_listen(self):

        return self.enabled and self.mic is not None and self.mic.connected

    # Calibration ---------------------------------------------------------

    def learn(self, levels, source):

        if len(levels) < int(0.5 / CHUNK_SECONDS):
            return False

        self.echo_db, self.threshold = threshold_from_levels(levels)

        print(
            f"[{NAME}] Barge-in: my voice is {self.echo_db:.1f} dB in the "
            f"mic ({source}); interrupting needs > {self.threshold:.1f} dB "
            f"for {BARGE_IN_MIN_MS} ms."
        )

        return True

    def calibrate(self, tts, phrase):
        """Speak phrase and measure how loud it is in the mic."""

        if not self.enabled or BARGE_IN_DB is not None:
            return

        if not BARGE_IN_CALIBRATE:
            print(f"[{NAME}] Barge-in: learning my echo level from the first reply.")
            return

        # The mic may still be starting.
        deadline = self.clock() + 3

        while self.mic is not None and not self.mic.connected and self.clock() < deadline:
            time.sleep(0.1)

        if not self.can_listen():
            print(
                f"[{NAME}] Barge-in: no microphone yet, the echo level is "
                "measured during the first reply instead."
            )
            return

        job = tts.say(phrase)
        levels = []

        while not job.done.is_set():

            chunk = self.mic.read(timeout=0.05)

            if chunk is None:
                continue

            if self._audible(job, self.clock()):
                levels.append(get_db(chunk))

        if not self.learn(levels, "calibration"):
            print(
                f"[{NAME}] Barge-in: calibration heard too little, the echo "
                "level is measured during the first reply instead."
            )

    def _audible(self, job, now):

        if job.first_audio is None or now < job.first_audio + job.audible_delay():
            return False

        return not job.sentence_starting(now, BARGE_IN_IGNORE_START_MS / 1000)

    # While JARVIS speaks -------------------------------------------------

    def watch(
        self, job, abort_llm=None, on_first_audio=None, on_listen=None,
        should_stop_recording=None
    ):
        """
        Wait until job has been spoken, listening for the user. Returns
        a Result. abort_llm() stops the LLM, on_first_audio() runs once
        audio starts, on_listen() once the user is heard for real.
        """

        result = Result()
        told = [False]

        def first_audio():

            if not told[0] and job.first_audio is not None:
                told[0] = True

                if on_first_audio is not None:
                    on_first_audio()

        if not self.can_listen():

            while not job.wait(0.05):
                first_audio()

            first_audio()

            return result

        guessed = self.threshold is None
        gate = EchoGate(
            self.threshold if not guessed else BARGE_IN_GUESS_DB
        )

        preroll = deque(maxlen=int(
            (PREROLL_SECONDS + BARGE_IN_MIN_MS / 1000) / CHUNK_SECONDS
        ) + 1)

        levels = []

        while not job.done.is_set():

            first_audio()

            if not self.mic.connected:
                job.wait(0.05)
                continue

            chunk = self.mic.read(timeout=0.05)

            if chunk is None:
                continue

            now = self.clock()
            db = get_db(chunk)

            preroll.append(chunk)

            show_mic_level(db, round(gate.threshold))

            playing = job.first_audio is not None
            ignore = playing and job.sentence_starting(
                now, BARGE_IN_IGNORE_START_MS / 1000
            )

            if guessed and self._audible(job, now):
                levels.append(db)

            if not gate.feed(db, ignore):
                continue

            # Loud enough for long enough: pause and check.
            job.pause()

            paused_at = now
            heard = job.recent_sentences(now)
            frames = list(preroll)

            text = self._quick_transcription(frames)

            is_user, reason = check_speech(text, heard)

            if not is_user:

                result.false_triggers += 1

                print(
                    f"[{NAME}] Barge-in: false trigger, {reason}: {text!r}. "
                    f"Continuing (trigger level now "
                    f"{gate.threshold + BARGE_IN_FALSE_TRIGGER_RAISE_DB:.1f} dB)."
                )

                gate.raise_level()
                preroll.clear()

                # Echo heard during the check doesn't count as calibration.
                levels.clear()

                job.resume()

                continue

            # It's the user.
            result.interrupted = True
            result.spoken = job.spoken_text(at=paused_at)

            job.interrupted_at = paused_at
            job.cancel()

            if abort_llm is not None:
                abort_llm()

            print(f"[{NAME}] Barge-in: you interrupted me ({reason}: {text!r}).")

            if on_listen is not None:
                on_listen()

            audio = record_until_silence(
                self.mic, should_stop_recording, frames=frames
            )

            full = self.transcribe(audio) if audio else ""

            if not full or is_hallucination(full):
                full = text

            result.heard = full

            if is_stop_request(full):
                result.stopped = True
                print(f"[{NAME}] Barge-in: stopping ({full!r}).")
            else:
                result.command = full

            return result

        first_audio()

        if guessed and self.threshold is None:
            self.learn(levels, "first reply")

        return result

    def _quick_transcription(self, frames):
        """
        Record up to BARGE_IN_VERIFY_SECONDS more and transcribe it.
        The mic is read the whole time, also while Whisper runs, so
        nothing the user says is lost.
        """

        wanted = int((PREROLL_SECONDS + BARGE_IN_VERIFY_SECONDS) / CHUNK_SECONDS)

        while len(frames) < wanted and self.mic.connected:

            chunk = self.mic.read(timeout=0.1)

            if chunk is not None:
                frames.append(chunk)

        audio = b"".join(frames)
        out = {}

        def run():
            try:
                out["text"] = self.transcribe(audio)
            except Exception as e:
                print(f"[{NAME}] Barge-in: transcription failed: {e}")
                out["text"] = ""

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        while thread.is_alive():

            chunk = self.mic.read(timeout=0.05)

            if chunk is not None:
                frames.append(chunk)

        return out.get("text", "")
