import re
import time

from threading import Thread, Event

import commands

from arduino import Arduino
from audio_input import (
    load_whisper,
    warmup_whisper,
    EchoCanceller,
    Microphone,
    get_db,
    record_until_silence,
    transcribe
)
from barge_in import BargeIn
from brain import get_brain, set_user_busy
from camera import (
    start_face_detection,
    stop_face_detection,
    get_face_results,
    register_person_by_name,
    vision_pause_event
)
from commands import route_command
from config import (
    NAME,
    CALLNAME,
    MIN_VOLUME,
    STREAM_ENABLED,
    WAKEWORD,
    BARGE_IN_ENABLED,
    BARGE_IN_ECHO_CANCEL,
    BARGE_IN_REQUIRE_WAKEWORD
)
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
from shutdown import install as install_ctrl_c, start_deadline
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
        self.mic = None
        self.tts = None
        self.camera_thread = None
        self.object_thread = None
        self.brain = None
        self.echo_cancel = None
        self.barge = None


def start_up(res):

    res.model = load_whisper()

    warmup_whisper(res.model)

    voice = load_voice()

    object_detection_ready = load_object_detector()

    res.arduino = Arduino()

    # Conversation memory: opens the database and starts its
    # background worker (see brain.py).
    res.brain = get_brain()

    if BARGE_IN_ENABLED and BARGE_IN_ECHO_CANCEL:

        echo_cancel = EchoCanceller()

        if echo_cancel.start():
            res.echo_cancel = echo_cancel

    # Keeps looking for the microphone if it isn't there (yet).
    res.mic = Microphone(echo_cancel=res.echo_cancel)
    res.mic.start()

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

    # Listens while JARVIS speaks, so it can be interrupted.
    res.barge = BargeIn(res.mic, lambda audio: transcribe(res.model, audio))

    # Measures how loud JARVIS's own voice is in the mic.
    res.barge.calibrate(res.tts, f"All systems online, {CALLNAME}.")


def current_person():
    """The recognized person if exactly one face is visible, else None."""

    try:
        results = get_face_results()
    except Exception:
        return None

    if len(results) == 1 and results[0].get("recognized"):
        return results[0]["name"]

    return None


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
    if res.mic is not None:
        try:
            res.mic.close()
            print(f"[{NAME}] Microphone closed.")
        except Exception as e:
            print(f"[{NAME}] Microphone cleanup error:", e)

    if res.echo_cancel is not None:
        res.echo_cancel.stop()

    # Finish writing the memory database.
    if res.brain is not None:
        try:
            res.brain.close()
        except Exception as e:
            print(f"[{NAME}] Memory cleanup error:", e)

    # 5. Turn off and close Arduino communication.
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


def main(model, arduino, mic, tts, barge=None):

    mode = "WAKE"
    waiting_for_command = False

    # Voice-controlled face registration
    pending_face_name = False

    # What the user said while interrupting JARVIS: the next command.
    pending_voice = None

    typed = False
    request_started = time.monotonic()

    if barge is None:
        barge = BargeIn(mic, lambda audio: transcribe(model, audio))

    def after_speaking(result):
        """Handle an interruption while JARVIS was speaking."""

        nonlocal pending_voice, mode, waiting_for_command

        if result.command:
            # Handled as the next command, without the wake word.
            pending_voice = result.command

        elif result.stopped:

            if is_quiet_command(result.heard or ""):
                mode = "WAKE"
                waiting_for_command = False

            print(f"[{NAME}] Stopped talking.")

    def talk(text):
        """Speak text; the user can talk over it. Returns the Result."""

        arduino.set_mode("TALK")

        job = tts.say(text)

        result = barge.watch(
            job,
            on_listen=lambda: arduino.set_mode("LISTEN"),
            should_stop_recording=ui.has_text
        )

        after_speaking(result)

        return result

    def answer_with_llm(user_input):
        """
        Stream qwen's reply into the speaker sentence by sentence.
        Returns (reply, result); reply is everything generated.
        """

        arduino.set_mode("THINK")

        job = tts.start_speech()
        stop_llm = Event()
        out = {}

        def produce():

            try:
                out["reply"] = ask_ai(
                    user_input,
                    on_sentence=job.add,
                    should_stop=stop_llm.is_set
                )

            except Exception as e:
                print(f"[{NAME}] LLM error: {e}")
                out["reply"] = (
                    f"I'm sorry, {CALLNAME}, my language model "
                    "isn't responding."
                )
                job.add(out["reply"])

            finally:
                job.close()

        thread = Thread(target=produce, daemon=True)
        thread.start()

        result = barge.watch(
            job,
            abort_llm=stop_llm.set,
            on_first_audio=lambda: arduino.set_mode("TALK"),
            on_listen=lambda: arduino.set_mode("LISTEN"),
            should_stop_recording=ui.has_text
        )

        thread.join(timeout=10)

        reply = out.get("reply", "")

        if job.first_audio is not None:
            heard = job.first_audio + job.audible_delay() - request_started
            print(
                f"[{NAME}] Reply timing: first sentence heard after "
                f"~{heard:.2f} s, finished after "
                f"{time.monotonic() - request_started:.2f} s."
            )

        if result.interrupted:
            print(f"{NAME}: {reply}")
            print(f"[{NAME}] (interrupted; heard: {result.spoken!r})")
        else:
            print(f"{NAME}: {reply}")

        after_speaking(result)

        return reply, result

    def remember_exchange(user_text, reply, result=None):

        interrupted = result is not None and result.interrupted

        add_to_history(
            user_text,
            result.spoken if interrupted else reply,
            source="text" if typed else "voice",
            interrupted=interrupted,
            person=current_person()
        )

    arduino.set_mode("SLEEP")

    print(f"[{NAME}] Main system started.")

    while True:

        # Background memory work may run while nobody is talking.
        if pending_voice is None:
            set_user_busy(False)

        # Typed text goes first and never needs the wake word.
        typed_text = ui.get_text() if pending_voice is None else None

        typed = typed_text is not None

        barged = pending_voice is not None

        if barged:

            set_user_busy(True)

            request_started = time.monotonic()

            arduino.set_mode("THINK")

            raw_input = pending_voice
            pending_voice = None

            user_input = clean_voice(raw_input)

            print("[You]:", raw_input)

            # JARVIS was talking to the user, so no wake word needed.
            if not BARGE_IN_REQUIRE_WAKEWORD:
                waiting_for_command = True

        elif typed:

            set_user_busy(True)

            request_started = time.monotonic()

            arduino.set_mode("THINK")

            raw_input = typed_text

            user_input = clean_typed(raw_input)

            print("[You typed]:", raw_input)

        else:

            # Never waits long, so typed text is handled even when
            # the microphone is gone.
            data = mic.read()

            if data is None:
                continue

            db = get_db(data)

            show_mic_level(db, MIN_VOLUME)

            if db <= MIN_VOLUME:
                continue

            arduino.set_mode("LISTEN")

            # Background memory work stops so Ollama is free.
            set_user_busy(True)

            print(f"[{NAME}] Speaking detected...")

            # Typing something stops the recording, so noise in the
            # room (or of the keyboard) doesn't delay the answer.
            audio_data = record_until_silence(mic, ui.has_text)

            if audio_data is None:

                # The microphone was lost: don't stay on LISTEN.
                if not ui.has_text():
                    go_idle(arduino, mode)

                continue

            arduino.set_mode("THINK")

            print(f"[{NAME}] Processing...")

            request_started = time.monotonic()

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

                remember_exchange(user_input, reply, talk(reply))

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

                talk(reply)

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

            remember_exchange(raw_input, reply, talk(reply))

            go_idle(arduino, mode)

            continue

        if wants_quiet:

            mode = "WAKE"

            waiting_for_command = False

            print(
                f"[{NAME}] Quiet mode enabled, "
                f"{CALLNAME}."
            )

            reply = f"Quiet mode enabled, {CALLNAME}."

            remember_exchange(user_input, reply, talk(reply))

            arduino.set_mode("SLEEP")

            continue

        if wants_always_listen:

            mode = "ALWAYS"

            print(
                f"[{NAME}] Always listening mode enabled, "
                f"{CALLNAME}."
            )

            reply = f"Always listening mode enabled, {CALLNAME}."

            remember_exchange(user_input, reply, talk(reply))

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

                    talk(f"Yes, {CALLNAME}?")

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

            remember_exchange(user_input, reply)

            arduino.set_mode("TALK")

            # Wait for the goodbye message to finish playing.
            tts.speak(reply)

            print(f"[{NAME}] Goodbye message finished.")

            arduino.set_mode("OFF")

            return

        reply, pending_face_name = route_command(user_input)

        # Forgetting isn't stored, or it would be remembered again.
        private = commands.skip_memory

        if reply is None:

            reply, result = answer_with_llm(user_input)

        else:

            print(f"{NAME}: {reply}")

            result = talk(reply)

        if not private:
            remember_exchange(user_input, reply, result)

        go_idle(arduino, mode)


if __name__ == "__main__":

    res = Resources()

    install_ctrl_c()

    try:
        ui.start()

        start_up(res)

        main(res.model, res.arduino, res.mic, res.tts, res.barge)

    except KeyboardInterrupt:
        print(f"\n[{NAME}] Interrupted by user.")

    except Exception as e:
        print(f"\n[{NAME}] Unexpected error: {e}")
        raise

    finally:
        # A device that hangs must not keep JARVIS from quitting.
        start_deadline()

        try:
            cleanup(res)

            print(f"[{NAME}] Shutdown complete.")

        finally:
            ui.close()
