from math import gcd

import numpy as np
import pyaudio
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
from ui import show_mic_level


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


def find_mic(p):

    target = MIC_NAME

    for i in range(p.get_device_count()):

        info = p.get_device_info_by_index(i)

        if info["maxInputChannels"] > 0:

            name = info["name"]

            if target.lower() in name.lower():

                print(f"[{NAME}] Using microphone: {name}")

                return i

    raise Exception("USB microphone not found!")


def open_mic_stream(p, device_index):

    return p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=RATE,
        input=True,
        input_device_index=device_index,
        frames_per_buffer=CHUNK_SIZE
    )


def read_chunk(stream):

    return stream.read(
        CHUNK_SIZE,
        exception_on_overflow=False
    )


def get_db(block):

    data = np.frombuffer(
        block,
        dtype=np.int16
    ).astype(np.float32)

    rms = np.sqrt(np.mean(data ** 2))

    return 20 * np.log10(rms) if rms > 0 else -100


def record_until_silence(stream, should_stop=None):
    """
    Returns the recording, or None if should_stop() became true (text
    was typed, which is answered first).
    """

    max_chunks = int(MAX_RECORD_SECONDS * RATE / CHUNK_SIZE)

    frames = []

    silence_count = 0

    while True:

        if should_stop is not None and should_stop():
            return None

        chunk = read_chunk(stream)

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
