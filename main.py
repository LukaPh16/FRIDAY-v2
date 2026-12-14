import re

from threading import Thread

import pyaudio

from arduino import Arduino
from audio_input import (
    load_whisper,
    warmup_whisper,
    find_mic,
    open_mic_stream,
    read_chunk,
    get_db,
    record_until_silence,
    transcribe
)
from camera import (
    start_face_detection,
    stop_face_detection,
    get_face_results,
    register_person_by_name,
    vision_pause_event
)
from commands import route_command
from config import NAME, CALLNAME, MIN_VOLUME, STREAM_ENABLED, WAKEWORD
from intent import (
    split_wakeword,
    is_goodbye,
    is_quiet_command,
    is_always_listen_command,
    is_cancel,
    extract_person_name
)
from llm import warmup_ollama, ask_ai, add_to_history
from objects import (
    load_object_detector,
    start_object_detection,
    stop_object_detection,
    get_object_detections
)
from stream import start_stream_server, stop_stream_server
from tts import load_voice, TTSEngine
from ui import ui, show_mic_level


class Resources:
    """
    Everything cleanup() has to release. Fields stay None until
    their startup step succeeds, so a failed startup only cleans
    up what was actually created.
    """

    def __init__(self):

        self.model = None
        self.arduino = None
        self.p = None
        self.stream = None
        self.tts = None
        self.camera_thread = None
        self.object_thread = None


def start_up(res):

    res.model = load_whisper()

    warmup_whisper(res.model)

    voice = load_voice()

    object_detection_ready = load_object_detector()

    res.arduino = Arduino()

    # One PyAudio instance is used for finding the mic and
    # opening the stream, and is terminated in cleanup().
    res.p = pyaudio.PyAudio()

    device_index = find_mic(res.p)

    res.stream = open_mic_stream(res.p, device_index)

    print(f"[{NAME}] Listening...")

    warmup_ollama()

    # Camera and YOLO pause while JARVIS speaks so speech is
    # generated in real time.
    res.tts = TTSEngine(voice, speaking_event=vision_pause_event)

    res.camera_thread = Thread(
        target=start_face_detection,
        daemon=True
    )

    res.camera_thread.start()

    if STREAM_ENABLED:

        start_stream_server(
            faces=get_face_results,
            objects=get_object_detections,
            state=lambda: res.arduino.mode
        )

    # Without YOLO, JARVIS keeps working and says detection
    # isn't available.
    if object_detection_ready:

        res.object_thread = Thread(
            target=start_object_detection,
            daemon=True
        )

        res.object_thread.start()


def cleanup(res):

    print(f"\n[{NAME}] Cleaning up resources...")

    # Stop object detection first: it reads camera frames.
    if res.object_thread is not None:
        try:
            stop_object_detection()

            if res.object_thread.is_alive():
                res.object_thread.join(timeout=3)

                if res.object_thread.is_alive():
                    print(
                        f"[{NAME}] Warning: Object detection "
                        "thread has not stopped yet."
                    )
                else:
                    print(f"[{NAME}] Object detection thread stopped.")

        except Exception as e:
            print(f"[{NAME}] Object detection cleanup error:", e)

    # Disconnect live view viewers before their frames stop.
    try:
        stop_stream_server()
    except Exception as e:
        print(f"[{NAME}] Camera view cleanup error:", e)

    # 1. Stop the camera thread.
    if res.camera_thread is not None:
        try:
            stop_face_detection()

            if res.camera_thread.is_alive():
                res.camera_thread.join(timeout=3)

                if res.camera_thread.is_alive():
                    print(
                        f"[{NAME}] Warning: Camera thread "
                        "has not stopped yet."
                    )
                else:
                    print(f"[{NAME}] Camera thread stopped.")

        except Exception as e:
            print(f"[{NAME}] Camera cleanup error:", e)

    if res.tts is not None:

        # 2. Stop any remaining audio playback.
        try:
            res.tts.stop_playback()
        except Exception as e:
            print(f"[{NAME}] Audio playback cleanup:", e)

        # 3. Stop the TTS worker.
        try:
            res.tts.shutdown()
        except Exception as e:
            print(f"[{NAME}] TTS cleanup:", e)

    # 4. Close the microphone.
    if res.stream is not None:
        try:
            if res.stream.is_active():
                res.stream.stop_stream()

            res.stream.close()

            print(f"[{NAME}] Microphone closed.")

        except Exception as e:
            print(f"[{NAME}] Microphone cleanup error:", e)

    # 5. Release PyAudio.
    if res.p is not None:
        try:
            res.p.terminate()
            print(f"[{NAME}] PyAudio released.")
        except Exception as e:
            print(f"[{NAME}] PyAudio cleanup error:", e)

    # 6. Turn off and close Arduino communication.
    if res.arduino is not None:
        try:
            if res.arduino.is_open:
                res.arduino.set_mode("OFF")
                res.arduino.close()

            print(f"[{NAME}] Arduino disconnected.")

        except Exception as e:
            print(f"[{NAME}] Arduino cleanup error:", e)

    print(f"[{NAME}] Cleanup finished.")


def go_idle(arduino, mode):

    if mode == "WAKE":
        arduino.set_mode("SLEEP")
    else:
        arduino.set_mode("IDLE")


def clean_voice(text):

    return re.sub(r"[.!?,]", "", text.lower()).strip()


def clean_typed(text):
    """Like clean_voice(), but keeps "3.5" and "example.com" whole."""

    return re.sub(r"[.!?,]+(?=\s|$)", "", text.lower()).strip()


def main(model, arduino, stream, tts):

    mode = "WAKE"
    waiting_for_command = False

    # Voice-controlled face registration
    pending_face_name = False

    arduino.set_mode("SLEEP")

    print(f"[{NAME}] Main system started.")

    while True:

        # Typed text goes first and never needs the wake word.
        typed_text = ui.get_text()

        typed = typed_text is not None

        if typed:

            arduino.set_mode("THINK")

            raw_input = typed_text

            user_input = clean_typed(raw_input)

            print("[You typed]:", raw_input)

        else:

            data = read_chunk(stream)

            db = get_db(data)

            show_mic_level(db, MIN_VOLUME)

            if db <= MIN_VOLUME:
                continue

            arduino.set_mode("LISTEN")

            print(f"[{NAME}] Speaking detected...")

            # Typing something stops the recording, so noise in the
            # room (or of the keyboard) doesn't delay the answer.
            audio_data = record_until_silence(stream, ui.has_text)

            if audio_data is None:
                continue

            arduino.set_mode("THINK")

            print(f"[{NAME}] Processing...")

            raw_input = transcribe(model, audio_data)

            # Strip punctuation in every mode so commands like
            # "Goodbye." match the same way they do in WAKE mode.
            user_input = clean_voice(raw_input)

            print("[You]:", raw_input)

        # The wake word at the start, after an optional greeting:
        # "jarvis ...", "hey jarvis ...", "ok jarvis ...".
        wake_heard, after_wake = split_wakeword(user_input)

        # Typed words aren't misheard: "travis is my friend" is about
        # Travis.
        if typed and WAKEWORD not in user_input.split()[:3]:
            wake_heard, after_wake = False, user_input

        # Whether JARVIS is being spoken to right now. The broader
        # mode phrases ("stay awake", "go to sleep") only count then,
        # so background talk doesn't switch modes. The original
        # "always listen" / "be quiet" work without the wake word, as
        # before.
        addressed = (
            typed
            or mode == "ALWAYS"
            or waiting_for_command
            or wake_heard
        )

        wants_quiet = is_quiet_command(user_input) and (
            addressed or "be quiet" in user_input
        )

        wants_always_listen = is_always_listen_command(user_input) and (
            addressed or "always listen" in user_input
        )

        if pending_face_name:

            if is_cancel(user_input):

                pending_face_name = False

                reply = (
                    f"Face registration cancelled, {CALLNAME}."
                )

                print(f"{NAME}: {reply}")

                arduino.set_mode("TALK")

                tts.speak(reply)

                go_idle(arduino, mode)

                continue

            if (
                is_goodbye(user_input)
                or wants_quiet
                or wants_always_listen
            ):

                # This is a command, not a name: drop the
                # registration and handle it normally below.
                pending_face_name = False

        if pending_face_name:

            # "His name is John." -> "John"
            person_name = extract_person_name(raw_input)

            if not person_name:

                reply = (
                    f"I didn't catch the name, {CALLNAME}. "
                    "Please say it again."
                )

                print(f"{NAME}: {reply}")

                arduino.set_mode("TALK")

                tts.speak(reply)

                # Keep waiting for a name.
                go_idle(arduino, mode)

                continue

            print(
                f"[{NAME}] Registering face for "
                f"{person_name}..."
            )

            success, result_message = register_person_by_name(
                person_name,
                timeout=10
            )

            pending_face_name = False

            if success:

                reply = (
                    f"I have saved the face as "
                    f"{result_message}, {CALLNAME}."
                )

            else:

                print(
                    f"[{NAME}] Registration failed: "
                    f"{result_message}"
                )

                reply = (
                    f"I couldn't save the face, {CALLNAME}. "
                    "Please ensure one person's face is "
                    "visible and try again."
                )

            print(f"{NAME}: {reply}")

            arduino.set_mode("TALK")

            tts.speak(reply)

            go_idle(arduino, mode)

            continue

        if wants_quiet:

            mode = "WAKE"

            waiting_for_command = False

            print(
                f"[{NAME}] Quiet mode enabled, "
                f"{CALLNAME}."
            )

            arduino.set_mode("TALK")

            tts.speak(
                f"Quiet mode enabled, {CALLNAME}."
            )

            arduino.set_mode("SLEEP")

            continue

        if wants_always_listen:

            mode = "ALWAYS"

            print(
                f"[{NAME}] Always listening mode enabled, "
                f"{CALLNAME}."
            )

            arduino.set_mode("TALK")

            tts.speak(
                f"Always listening mode enabled, "
                f"{CALLNAME}."
            )

            arduino.set_mode("IDLE")

            continue

        if typed and (after_wake or not wake_heard):

            # Straight to the command, in every mode.
            waiting_for_command = False

            if wake_heard:
                user_input = after_wake

        elif mode == "WAKE":

            if waiting_for_command:

                waiting_for_command = False

            else:

                if wake_heard and not after_wake:

                    print(f"[{NAME}]: Yes, {CALLNAME}?")

                    arduino.set_mode("TALK")

                    tts.speak(
                        f"Yes, {CALLNAME}?"
                    )

                    arduino.set_mode("LISTEN")

                    waiting_for_command = True

                    continue

                elif wake_heard:

                    user_input = after_wake

                else:

                    arduino.set_mode("SLEEP")

                    continue

        elif wake_heard:

            # "jarvis, what time is it" in always-listen mode.
            user_input = after_wake

        if not typed:
            print("[You said]:", user_input)

        if not user_input:

            go_idle(arduino, mode)

            continue

        if is_goodbye(user_input):

            reply = f"Goodbye, {CALLNAME}!"

            print(f"{NAME}: {reply}")

            arduino.set_mode("TALK")

            # Wait for the goodbye message to finish playing.
            tts.speak(reply)

            print(f"[{NAME}] Goodbye message finished.")

            arduino.set_mode("OFF")

            return

        reply, pending_face_name = route_command(user_input)

        if reply is None:

            arduino.set_mode("THINK")

            reply = ask_ai(user_input)

        add_to_history(user_input, reply)

        print(f"{NAME}: {reply}")

        arduino.set_mode("TALK")

        tts.speak(reply)

        go_idle(arduino, mode)


if __name__ == "__main__":

    res = Resources()

    try:
        ui.start()

        start_up(res)

        main(res.model, res.arduino, res.stream, res.tts)

    except KeyboardInterrupt:
        print(f"\n[{NAME}] Interrupted by user.")

    except Exception as e:
        print(f"\n[{NAME}] Unexpected error: {e}")
        raise

    finally:
        try:
            cleanup(res)

            print(f"[{NAME}] Shutdown complete.")

        finally:
            ui.close()
