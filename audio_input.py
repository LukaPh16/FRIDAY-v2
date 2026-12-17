import os
import re
import select
import subprocess
import threading
import time

from collections import deque
from math import gcd

import numpy as np
import whisper

from scipy.signal import resample_poly

from config import (
    NAME,
    RATE,
    TARGET_RATE,
    CHUNK_SIZE,
    MIN_VOLUME,
    SILENCE_THRESHOLD,
    SILENCE_LIMIT,
    MAX_RECORD_SECONDS,
    MIC_NAME,
    WHISPER_MODEL,
    WHISPER_PROMPT,
    WHISPER_NO_SPEECH_THRESHOLD,
    WHISPER_MIN_AVG_LOGPROB
)
from ui import ui, show_mic_level


def load_whisper():

    print(f"[{NAME}] Loading Whisper...")

    return whisper.load_model(
        WHISPER_MODEL,
        device="cuda"
    )


def warmup_whisper(model):
    """
    Transcribe one second of silence. The first transcription after
    loading sets up the GPU and takes several seconds; doing it at
    startup keeps the first real voice command fast.
    """

    print(f"[{NAME}] Warming up Whisper...")

    # 16-bit samples: two bytes each.
    transcribe(model, bytes(RATE * 2))

    print(f"[{NAME}] Whisper ready!")


def find_mic():
    """
    The ALSA device of the microphone named MIC_NAME, or None. Looked up
    again on every (re)connect: card numbers change.
    """

    try:
        listing = subprocess.run(
            ["arecord", "-l"],
            capture_output=True,
            text=True,
            timeout=5,
            env={**os.environ, "LC_ALL": "C"}
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    # "Card: device", each part matched on its own, so "USB Composite
    # Device: Audio" also finds a device ALSA calls "USB Audio".
    want_card, _, want_name = MIC_NAME.lower().partition(":")
    want_card, want_name = want_card.strip(), want_name.strip()

    # card 0: Device [USB Composite Device], device 0: USB Audio [USB Audio]
    for card, card_name, device, name in re.findall(
        r"^card \d+: (\S+) \[(.*?)\], device (\d+): .*\[(.*?)\]$",
        listing,
        re.MULTILINE
    ):
        if want_card in card_name.lower() and want_name in name.lower():
            return f"plughw:CARD={card},DEV={device}"

    return None


class EchoCanceller:
    """
    PulseAudio's echo canceller (module-echo-cancel, WebRTC) between
    the mic and the speaker, for BARGE_IN_ECHO_CANCEL. It is loaded
    while JARVIS runs and unloaded when it stops, so nothing changes
    for good. While it's loaded the mic is recorded from its output
    source through PulseAudio, and JARVIS plays through its sink
    (PULSE_SINK), so it knows what to remove.
    """

    SOURCE = "jarvis_ec_source"
    SINK = "jarvis_ec_sink"

    def __init__(self):

        self.module = None

    @staticmethod
    def _pactl(*args):

        return subprocess.run(
            ["pactl", *args], capture_output=True, text=True, timeout=10,
            env={**os.environ, "LC_ALL": "C"}
        )

    def mic_source(self):
        """PulseAudio's name for MIC_NAME's input, or None."""

        want = MIC_NAME.split(":")[0].strip().lower().replace(" ", "_")

        for line in self._pactl("list", "short", "sources").stdout.splitlines():

            parts = line.split("\t")

            if len(parts) > 1 and want in parts[1].lower() and \
                    not parts[1].endswith(".monitor"):
                return parts[1]

        return None

    def start(self):

        try:
            source = self.mic_source()
            sink = self._pactl("get-default-sink").stdout.strip()

            if not source or not sink:
                print(
                    f"[{NAME}] Echo cancelling: microphone or speaker not "
                    "found in PulseAudio, not used."
                )
                return False

            result = self._pactl(
                "load-module", "module-echo-cancel", "aec_method=webrtc",
                f"source_master={source}", f"sink_master={sink}",
                f"source_name={self.SOURCE}", f"sink_name={self.SINK}",
                "use_master_format=1"
            )

            if result.returncode != 0:
                print(
                    f"[{NAME}] Echo cancelling could not be loaded: "
                    f"{result.stderr.strip()}"
                )
                return False

            self.module = result.stdout.strip()

        except (OSError, subprocess.SubprocessError) as e:
            print(f"[{NAME}] Echo cancelling not available: {e}")
            return False

        # Piper's output goes through the canceller.
        os.environ["PULSE_SINK"] = self.SINK

        print(
            f"[{NAME}] Echo cancelling on (module {self.module}: "
            f"{source} + {sink})."
        )

        return True

    def stop(self):

        if self.module is None:
            return

        try:
            self._pactl("unload-module", self.module)
            print(f"[{NAME}] Echo cancelling unloaded.")
        except (OSError, subprocess.SubprocessError):
            pass

        os.environ.pop("PULSE_SINK", None)
        self.module = None


class Microphone:
    """
    Records with arecord in a separate process, and starts it again when
    the microphone disappears. A USB microphone that dies can leave the
    program reading it stuck for good; this way that is only arecord,
    and never JARVIS.
    """

    # No sound data for this long (seconds) means the mic is gone.
    LOST_AFTER = 1.5

    RECONNECT_DELAY = 0.5

    # Sound older than this is dropped when the main loop comes back
    # from doing something else (e.g. speaking).
    STALE_AFTER = 0.5

    def __init__(self, echo_cancel=None):

        # EchoCanceller that is running, or None for plain arecord.
        self.echo_cancel = echo_cancel

        self.connected = False
        self.process = None
        self.last_read = 0.0

        # About two seconds.
        self.chunks = deque(maxlen=2 * RATE // CHUNK_SIZE)
        self.condition = threading.Condition()
        self.stop_event = threading.Event()

        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):

        self.thread.start()

    def read(self, timeout=0.2):
        """The next CHUNK_SIZE samples, or None if there are none."""

        with self.condition:

            now = time.monotonic()

            if now - self.last_read > self.STALE_AFTER:
                self.chunks.clear()

            self.condition.wait_for(lambda: self.chunks, timeout)

            self.last_read = time.monotonic()

            return self.chunks.popleft() if self.chunks else None

    def close(self):

        self.stop_event.set()
        self._kill()
        self.thread.join(timeout=2)

    def _kill(self):

        process = self.process

        if process is not None:
            try:
                process.kill()
                process.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                # Stuck in the driver. It ends once that lets go.
                pass

    def _run(self):

        # Print a problem once, not on every attempt.
        warned = False

        while not self.stop_event.is_set():

            if self.echo_cancel is not None:
                device = "pulse:" + EchoCanceller.SOURCE
            else:
                device = find_mic()

            if device is not None and self._record(device):
                warned = False

            if self.stop_event.is_set():
                break

            if not warned:
                print(
                    f"[{NAME}] Microphone not available. It is used "
                    "as soon as it is turned on."
                )
                warned = True
                ui.set_status("mic", "off (turn it on to use it)")

            self.stop_event.wait(self.RECONNECT_DELAY)

    def _record(self, device):
        """Record until the mic is lost. Returns True if it worked."""

        if device.startswith("pulse:"):
            command = [
                "parecord", "--raw", "--format=s16le", "--channels=1",
                f"--rate={RATE}", f"--device={device[6:]}",
                "--latency-msec=20"
            ]
        else:
            command = [
                "arecord", "-q", "-D", device, "-t", "raw",
                "-f", "S16_LE", "-c", "1", "-r", str(RATE),
                "--period-time=20000", "--buffer-time=200000"
            ]

        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # Ctrl+C in the terminal is for JARVIS only.
                start_new_session=True
            )
        except OSError as e:
            print(f"[{NAME}] Could not run arecord: {e}")
            return False

        output = self.process.stdout
        chunk_bytes = CHUNK_SIZE * 2
        data = b""

        try:
            while not self.stop_event.is_set():

                ready, _, _ = select.select(
                    [output], [], [], self.LOST_AFTER
                )

                new = os.read(output.fileno(), 65536) if ready else b""

                if not new:
                    break

                if not self.connected:
                    print(f"[{NAME}] Using microphone: {device}")
                    ui.set_status("mic", "on")
                    self.connected = True

                data += new

                with self.condition:

                    while len(data) >= chunk_bytes:
                        self.chunks.append(data[:chunk_bytes])
                        data = data[chunk_bytes:]

                    self.condition.notify()

            return self.connected

        finally:
            self.connected = False
            self._kill()
            output.close()


def get_db(block):

    data = np.frombuffer(
        block,
        dtype=np.int16
    ).astype(np.float32)

    rms = np.sqrt(np.mean(data ** 2))

    return 20 * np.log10(rms) if rms > 0 else -100


def record_until_silence(mic, should_stop=None, frames=None):
    """
    Returns the recording, or None if should_stop() became true (text
    was typed, which is answered first) or the microphone was lost.
    frames: audio already recorded (e.g. when interrupting JARVIS),
    which the recording continues.
    """

    max_chunks = int(MAX_RECORD_SECONDS * RATE / CHUNK_SIZE)

    frames = list(frames or [])

    silence_count = 0

    while True:

        if should_stop is not None and should_stop():
            return None

        chunk = mic.read()

        if chunk is None:

            if not mic.connected:
                return None

            continue

        frames.append(chunk)

        db = get_db(chunk)

        show_mic_level(db, MIN_VOLUME)

        if db < SILENCE_THRESHOLD:

            silence_count += 1

        else:

            silence_count = 0

        if silence_count > SILENCE_LIMIT:
            break

        if len(frames) >= max_chunks:
            print(f"[{NAME}] Maximum recording length reached.")
            break

    return b"".join(frames)


def resample_to_16k(audio_data):

    # Convert 48 kHz to 16 kHz.
    audio_np = (
        np.frombuffer(
            audio_data,
            np.int16
        ).astype(np.float32) / 32768.0
    )

    divisor = gcd(RATE, TARGET_RATE)

    return resample_poly(
        audio_np,
        TARGET_RATE // divisor,
        RATE // divisor
    ).astype(np.float32)


def transcribe(model, audio_data):

    audio_np = resample_to_16k(audio_data)

    result = model.transcribe(
        audio_np,
        language="en",
        initial_prompt=WHISPER_PROMPT
    )

    return speech_text(result)


def speech_text(result):
    """
    Join the segments Whisper is fairly sure are real speech. With
    WHISPER_PROMPT set, silence or noise can come back as "Jarvis",
    which would wake the assistant by itself; such segments are
    dropped and logged. Returns "" if nothing is left, which the main
    loop ignores.
    """

    segments = result.get("segments")

    # No segment info: nothing to judge by, keep the text as it was.
    if not segments:
        return result.get("text", "").strip()

    kept = []

    for segment in segments:

        text = segment.get("text", "").strip()

        no_speech = segment.get("no_speech_prob", 0.0)
        logprob = segment.get("avg_logprob", 0.0)

        too_quiet = no_speech >= WHISPER_NO_SPEECH_THRESHOLD

        too_unsure = (
            WHISPER_MIN_AVG_LOGPROB is not None
            and logprob < WHISPER_MIN_AVG_LOGPROB
        )

        if too_quiet or too_unsure:

            print(
                f"[{NAME}] Discarded {text!r} "
                f"(no_speech={no_speech:.2f}, logprob={logprob:.2f})"
            )

            continue

        kept.append(text)

    return " ".join(t for t in kept if t).strip()
