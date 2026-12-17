import os
import time

from collections import deque
from queue import Empty, Queue
from threading import Thread, Event, Lock

import numpy as np
import sounddevice as sd

from piper import PiperVoice

from config import (
    NAME,
    TTS_MODEL,
    TTS_CONFIG,
    TTS_FALLBACK_MODEL,
    TTS_FALLBACK_CONFIG,
    JARVIS_VOICE_REPO,
    JARVIS_VOICE_DIR,
)

# Seconds of audio the sound card / PulseAudio keeps buffered.
OUTPUT_LATENCY = 0.3

# Extra delay of the Bluetooth speaker itself, waited out before
# speak() returns.
BLUETOOTH_DELAY = 0.15

# If the sound card asks for no audio for this long, it has died and
# the output is opened again. Otherwise speak() would wait forever.
OUTPUT_STALLED = 2.0


class Mark:
    """
    Placed between audio in the queue: the callback runs (with the
    time) when playback reaches it, e.g. when a sentence starts or
    ends. Must be quick, it runs on the audio thread.
    """

    __slots__ = ("callback",)

    def __init__(self, callback):

        self.callback = callback


class AudioPlayer:
    """
    One output stream that stays open for JARVIS's whole run and
    plays silence when there is nothing to say.

    The speaker is Bluetooth (via PulseAudio). PulseAudio suspends
    an idle Bluetooth sink, and opening a new stream per reply wakes
    it up, which made speech stall after the first few words. Keeping
    the stream open keeps the sink awake.

    The PortAudio callback pulls audio from a queue on its own
    thread, so a late chunk plays as silence instead of starving
    ALSA (underrun).
    """

    def __init__(self, sample_rate):

        self.sample_rate = sample_rate
        self.items = deque()
        self.offset = 0
        self.lock = Lock()
        self.stream = None
        self.last_callback = 0.0

        # True while a reply is being played; used to count gaps.
        self.active = False
        self.gaps = 0

        # While paused, silence is played and the queue is kept.
        self.paused = False

    def start(self):

        if self.stalled():
            self.close()

        if self.stream is not None:
            return

        self.last_callback = time.monotonic()

        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self.callback,
            # latency="high" is only ~35 ms through PulseAudio,
            # far too small for Bluetooth.
            latency=OUTPUT_LATENCY
        )

        self.stream.start()

    def stalled(self):

        return (
            self.stream is not None
            and time.monotonic() - self.last_callback > OUTPUT_STALLED
        )

    def add(self, audio):

        with self.lock:
            self.items.append(audio)

    def end(self):
        """
        Mark the end of a reply. Returns an Event that is set once
        all of the reply has been handed to the sound card.
        """

        marker = Event()

        with self.lock:
            self.items.append(marker)

        return marker

    def pause(self):
        """Stop sending audio to the sound card, but keep it."""

        with self.lock:
            self.paused = True

    def resume(self):

        with self.lock:
            self.paused = False

    def clear(self):
        """Drop everything queued (used when speech is interrupted)."""

        with self.lock:

            for item in self.items:
                if isinstance(item, Event):
                    item.set()

            self.items.clear()
            self.offset = 0
            self.active = False
            self.paused = False

    def take_gaps(self):

        with self.lock:
            gaps = self.gaps
            self.gaps = 0

        return gaps

    def callback(self, outdata, frames, time_info, status):

        self.last_callback = time.monotonic()

        out = outdata[:, 0]
        filled = 0

        with self.lock:

            if self.paused:
                outdata[:] = 0
                return

            while filled < frames and self.items:

                item = self.items[0]

                if isinstance(item, Event):
                    # End of a reply.
                    self.items.popleft()
                    self.active = False
                    item.set()
                    continue

                if isinstance(item, Mark):
                    self.items.popleft()
                    item.callback(time.monotonic())
                    continue

                n = min(frames - filled, len(item) - self.offset)

                out[filled:filled + n] = item[self.offset:self.offset + n]

                filled += n
                self.offset += n

                if self.offset >= len(item):
                    self.items.popleft()
                    self.offset = 0

            # Silence for whatever isn't filled.
            out[filled:] = 0

            if self.active and filled < frames:
                # The next sentence wasn't ready yet.
                self.gaps += 1

    def close(self):

        stream = self.stream

        if stream is None:
            return

        self.stream = None

        def close_stream():
            try:
                stream.abort()
                stream.close()
            except Exception as e:
                print(f"[{NAME}] Could not close audio output:", e)

        # Closing a dead device can hang, so don't wait for it long.
        thread = Thread(target=close_stream, daemon=True)
        thread.start()
        thread.join(timeout=2)


def _voice_present(model, config):

    return os.path.isfile(model) and os.path.isfile(config)


def _download_jarvis_voice():
    """
    Download the Jarvis voice repo into JARVIS_VOICE_DIR.
    Returns True if the model files are there afterwards.
    """

    print(
        f"[{NAME}] Jarvis voice not found, downloading "
        f"{JARVIS_VOICE_REPO} from Hugging Face into "
        f"{JARVIS_VOICE_DIR}..."
    )

    try:

        from huggingface_hub import snapshot_download

        # The repo is ~1.9 GB (high version, training checkpoints);
        # only fetch the model file and its .json that TTS_MODEL uses.
        model_in_repo = os.path.relpath(
            TTS_MODEL, JARVIS_VOICE_DIR
        ).replace(os.sep, "/")

        snapshot_download(
            repo_id=JARVIS_VOICE_REPO,
            local_dir=JARVIS_VOICE_DIR,
            allow_patterns=[model_in_repo, model_in_repo + ".json"]
        )

    except Exception as e:

        print(f"[{NAME}] WARNING: Could not download the Jarvis voice: {e}")
        return False

    if not _voice_present(TTS_MODEL, TTS_CONFIG):
        print(
            f"[{NAME}] WARNING: Download finished but {TTS_MODEL} "
            f"(or its .json) is still missing."
        )
        return False

    print(f"[{NAME}] Jarvis voice downloaded.")

    return True


def load_voice():

    print(f"[{NAME}] Loading Piper...")

    model, config = TTS_MODEL, TTS_CONFIG

    if not _voice_present(model, config) and not _download_jarvis_voice():

        if not _voice_present(TTS_FALLBACK_MODEL, TTS_FALLBACK_CONFIG):
            raise FileNotFoundError(
                f"No Piper voice found. Jarvis voice missing at "
                f"{TTS_MODEL} (and it could not be downloaded), and "
                f"fallback Amy voice missing at {TTS_FALLBACK_MODEL}."
            )

        print(
            f"[{NAME}] WARNING: Using the fallback Amy voice "
            f"({TTS_FALLBACK_MODEL})."
        )

        model, config = TTS_FALLBACK_MODEL, TTS_FALLBACK_CONFIG

    voice = PiperVoice.load(
        model,
        config_path=config
    )

    # The first synthesis is slower, so do it now instead of on
    # the first "Yes, sir?".
    for _ in voice.synthesize("Hello."):
        pass

    # TTSEngine opens the output stream at this rate, so it always
    # matches whichever voice was loaded.
    print(
        f"[{NAME}] Piper ready ({model}, "
        f"{voice.config.sample_rate} Hz)."
    )

    return voice


class SpeechJob:
    """
    One reply being spoken. Sentences can be added while earlier ones
    are already playing (streamed from the LLM). Keeps track of when
    each sentence started and finished playing, so an interrupted
    reply can be stored with only the part that was heard.
    """

    def __init__(self, engine):

        self.engine = engine
        self.texts = Queue()
        self.sentences = []
        self.started = {}
        self.finished = {}
        self.done = Event()
        self.cancelled = Event()
        self.closed = False

        # When the user interrupted, or None.
        self.interrupted_at = None

    # Used by whoever produces the reply

    def add(self, text):

        text = (text or "").strip()

        if not text or self.closed or self.cancelled.is_set():
            return

        self.sentences.append(text)
        self.texts.put((len(self.sentences) - 1, text))

    def close(self):
        """No more sentences will come."""

        if not self.closed:
            self.closed = True
            self.texts.put(None)

    # Used while it plays

    def pause(self):

        self.engine.player.pause()

    def resume(self):

        self.engine.player.resume()

    def cancel(self):
        """Stop for good and drop what hasn't played yet."""

        if self.interrupted_at is None:
            self.interrupted_at = time.monotonic()

        self.cancelled.set()
        self.engine.player.clear()
        self.close()

    def wait(self, timeout=None):

        return self.done.wait(timeout)

    @property
    def first_audio(self):
        """When the first sentence started playing, or None."""

        return self.started.get(0)

    def audible_delay(self):
        """Seconds from handing audio to the sound card to hearing it."""

        return self.engine.audible_delay()

    def spoken_sentences(self, at=None):
        """The sentences that finished playing (before time at)."""

        at = time.monotonic() if at is None else at
        delay = self.audible_delay()

        spoken = []

        for index, text in enumerate(self.sentences):

            end = self.finished.get(index)

            if end is None or end + delay > at:
                break

            spoken.append(text)

        return spoken

    def spoken_text(self, at=None):

        return " ".join(self.spoken_sentences(at))

    def recent_sentences(self, now=None):
        """
        What may be coming out of the speaker around now: the sentence
        playing, the one before and the one after it (for echo checks).
        """

        now = time.monotonic() if now is None else now

        playing = [i for i, start in self.started.items() if start <= now]

        if not playing:
            return self.sentences[:1]

        last = max(playing)

        return self.sentences[max(0, last - 1):last + 2]

    def sentence_starting(self, now, ignore):
        """
        True during the first ignore seconds after a sentence became
        audible (the Bluetooth speaker's start-up burst).
        """

        delay = self.audible_delay()

        return any(
            start + delay <= now < start + delay + ignore
            for start in self.started.values()
        )


class TTSEngine:

    def __init__(self, voice, speaking_event=None):

        self.voice = voice

        # Optional Event that is set while audio is being generated
        # and played (used to pause the camera and YOLO).
        self.speaking_event = speaking_event

        self.sample_rate = voice.config.sample_rate

        self.player = AudioPlayer(self.sample_rate)

        try:
            self.player.start()
        except Exception as e:
            # Retried on the next reply.
            print(f"[{NAME}] Could not open audio output:", e)

        self.queue = Queue()

        self.stop_event = Event()

        self.current = None

        self.thread = Thread(
            target=self.worker,
            daemon=True
        )

        self.thread.start()

    def audible_delay(self):

        stream = self.player.stream
        latency = stream.latency if stream is not None else OUTPUT_LATENCY

        return float(latency) + BLUETOOTH_DELAY

    def start_speech(self):
        """
        A SpeechJob: add() sentences to it as they come, close() when
        there are no more. Plays without blocking; job.wait() waits.
        """

        job = SpeechJob(self)

        if not self.thread.is_alive():
            print(f"[{NAME}] TTS worker is not running.")
            job.done.set()
            return job

        self.queue.put(job)

        return job

    def say(self, text):
        """Start speaking text without waiting. Returns the SpeechJob."""

        from llm import split_sentences

        job = self.start_speech()

        for sentence in split_sentences(text or ""):
            job.add(sentence)

        job.close()

        return job

    def speak(self, text):

        if not text:
            return

        job = self.say(text)

        # Wait for playback to finish, but don't hang if the
        # worker thread has died.
        while not job.done.wait(timeout=0.5):

            if not self.thread.is_alive():
                print(f"[{NAME}] TTS worker is not running.")
                return

    def play_job(self, job):

        # Piper synthesizes one sentence at a time. Each sentence is
        # played as soon as it's ready while the next one is being
        # synthesized (or generated by the LLM), so long replies
        # start right away.
        player = self.player
        speaking = False

        try:

            while True:

                # The LLM may still be writing the next sentence.
                item = None

                while item is None:

                    if self.stop_event.is_set() or job.cancelled.is_set():
                        return

                    try:
                        item = job.texts.get(timeout=0.05)
                    except Empty:
                        continue

                    if item is None:
                        break

                if item is None:
                    break

                index, text = item

                if not speaking:
                    speaking = True

                    if self.speaking_event is not None:
                        self.speaking_event.set()

                    player.start()
                    player.take_gaps()

                if player.stalled():
                    player.clear()
                    raise RuntimeError("audio output stopped responding")

                # Gaps only count inside a sentence: between sentences
                # JARVIS may be waiting for the LLM, which is normal.
                player.add(Mark(
                    lambda t, i=index: (
                        job.started.setdefault(i, t),
                        setattr(player, "active", True)
                    )
                ))

                for chunk in self.voice.synthesize(text):

                    if self.stop_event.is_set() or job.cancelled.is_set():
                        return

                    player.add(
                        chunk.audio_float_array
                        .astype(np.float32)
                        .reshape(-1)
                    )

                player.add(Mark(
                    lambda t, i=index: (
                        job.finished.setdefault(i, t),
                        setattr(player, "active", False)
                    )
                ))

            if not speaking:
                return

            marker = player.end()

            # Wait until the whole reply is handed to the sound card,
            # or for an interruption.
            while not marker.wait(timeout=0.05):

                if self.stop_event.is_set() or job.cancelled.is_set():
                    return

                if player.stalled():
                    player.clear()
                    raise RuntimeError("audio output stopped responding")

            # The sound card and Bluetooth still hold the last part,
            # so wait for it to be heard before returning (otherwise
            # the mic can pick up JARVIS's own voice).
            end = time.monotonic() + self.audible_delay()

            while time.monotonic() < end:

                if job.cancelled.is_set():
                    return

                time.sleep(0.02)

            gaps = player.take_gaps()

            if gaps:
                print(
                    f"[{NAME}] TTS: audio ran out {gaps} "
                    f"time(s) while speaking."
                )

        finally:

            if self.stop_event.is_set() or job.cancelled.is_set():
                # Interrupted: drop what's still queued.
                player.clear()

    def worker(self):

        while True:

            job = self.queue.get()

            try:

                # Shutdown signal
                if job is None:
                    return

                self.stop_event.clear()
                self.current = job

                self.play_job(job)

            except Exception as e:

                print(f"[{NAME}] TTS error:", e)

            finally:

                if self.speaking_event is not None:
                    self.speaking_event.clear()

                if job is not None:
                    self.current = None
                    job.done.set()

                self.queue.task_done()

    def stop_playback(self):

        self.stop_event.set()

        job = self.current

        if job is not None:
            job.cancel()

    def shutdown(self):

        self.queue.put(None)

        self.thread.join(timeout=3)

        self.player.close()

        print(f"[{NAME}] TTS worker stopped.")
