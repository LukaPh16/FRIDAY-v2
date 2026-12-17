"""
Test for losing USB devices while running: JARVIS must keep answering
typed text, find the devices again and always stop on Ctrl+C. Runs the
real main loop and terminal layout with a fake arecord, speaker,
Arduino and camera. No hardware needed.

Run: python test_recovery.py
"""

import os
import pty
import select
import signal
import subprocess
import sys
import tempfile
import time

# Acts like arecord. $MIC_DIR/state: "ok", "silent" (connected but
# dead, as when the USB controller hangs) or "gone".
FAKE_ARECORD = """#!{python}
import os, sys, time
path = os.environ["MIC_DIR"] + "/state"
state = lambda: open(path).read()
if "-l" in sys.argv:
    if state() != "gone":
        print("card 2: Device [USB Composite Device], "
              "device 0: USB Audio [Audio]")
    sys.exit()
while state() != "gone":
    if state() == "ok":
        os.write(1, bytes(1920))
    time.sleep(0.02)
"""

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def child(mode):
    """The JARVIS side, started by run_jarvis()."""

    import runpy
    import threading

    import arduino
    import audio_input
    import camera
    import config
    import llm
    import objects
    import tts

    class FakeArduino:
        mode = None
        is_open = True

        def set_mode(self, mode):
            self.mode = mode

        def close(self):
            if mode == "cleanup hangs":
                freeze()

    class FakeJob:
        first_audio = None

        def __init__(self):
            self.done = threading.Event()
            self.done.set()

        def wait(self, timeout=None):
            return True

        add = close = cancel = pause = resume = lambda self, *_: None

    class FakeTTS:
        def __init__(self, *_, **__):
            pass

        def speak(self, text):
            pass

        def say(self, text):
            return FakeJob()

        def start_speech(self):
            return FakeJob()

        stop_playback = shutdown = lambda self: None

    def freeze():
        """Block in C code for good, like a dead driver."""

        import ctypes

        libc = ctypes.CDLL(None)
        mutex = ctypes.create_string_buffer(64)
        libc.pthread_mutex_lock(mutex)
        libc.pthread_mutex_lock(mutex)

    config.STREAM_ENABLED = False
    arduino.Arduino = FakeArduino
    tts.TTSEngine = FakeTTS
    tts.load_voice = lambda: None
    llm.warmup_ollama = lambda: None
    audio_input.load_whisper = lambda: None
    audio_input.warmup_whisper = lambda model: None
    camera.start_face_detection = camera.camera_stop_event.wait
    objects.load_object_detector = lambda: False

    if mode == "main frozen":
        audio_input.Microphone.read = lambda self: freeze()

    runpy.run_path("main.py", run_name="__main__")


class Jarvis:

    def __init__(self, mode, directory):

        self.output = ""

        pid, self.terminal = pty.fork()

        if pid == 0:
            os.environ["TERM"] = "xterm"
            os.environ["MIC_DIR"] = directory
            # Never the real memory database.
            os.environ["JARVIS_MEMORY_DB"] = directory + "/memory.db"
            os.environ["PATH"] = directory + ":" + os.environ["PATH"]
            os.execv(sys.executable, [sys.executable, __file__, mode])

        self.pid = pid

        import fcntl
        import struct
        import termios
        fcntl.ioctl(self.terminal, termios.TIOCSWINSZ,
                    struct.pack("HHHH", 40, 120, 0, 0))

    def wait_for(self, text, timeout):
        """Seconds until text shows up from now on, or None."""

        started = time.monotonic()
        seen = ""

        while time.monotonic() - started < timeout:

            if select.select([self.terminal], [], [], 0.1)[0]:

                try:
                    new = os.read(self.terminal, 65536).decode(
                        "utf-8", "replace"
                    )
                except OSError:
                    break

                seen += new
                self.output += new

            if text in seen:
                return time.monotonic() - started

        return None

    def send(self, text):
        os.write(self.terminal, text.encode())

    def wait_exit(self, timeout):
        """Seconds until the process ended, or None."""

        started = time.monotonic()

        while time.monotonic() - started < timeout:

            self.wait_for("\0", 0.1)

            if os.waitpid(self.pid, os.WNOHANG)[0]:
                return time.monotonic() - started

        os.kill(self.pid, signal.SIGKILL)
        os.waitpid(self.pid, 0)

        return None


def seconds(value):
    return "never" if value is None else f"{value:.1f} s"


def main():

    with tempfile.TemporaryDirectory() as directory:

        path = directory + "/arecord"

        with open(path, "w") as file:
            file.write(FAKE_ARECORD.format(python=sys.executable))

        os.chmod(path, 0o755)

        def mic(state):
            with open(directory + "/state.new", "w") as file:
                file.write(state)
            os.replace(directory + "/state.new", directory + "/state")

        mic("ok")

        jarvis = Jarvis("normal", directory)

        check("starts", jarvis.wait_for("Main system started", 90)
              is not None)
        check("mic is read", jarvis.wait_for("-100.0 dB", 5) is not None)

        for state in ("silent", "gone"):

            mic(state)

            took = jarvis.wait_for("Microphone not available", 5)
            check(f"mic {state}: noticed", took is not None, seconds(took))

            jarvis.send("what time is it\r")
            took = jarvis.wait_for("JARVIS: ", 3)
            check(f"mic {state}: typed text is answered",
                  took is not None, seconds(took))

            mic("ok")
            took = jarvis.wait_for("Using microphone", 5)
            check(f"mic {state}: reconnects by itself",
                  took is not None, seconds(took))

        mic("silent")
        jarvis.wait_for("Microphone not available", 5)
        jarvis.send("\x03")
        took = jarvis.wait_exit(15)
        check("Ctrl+C without a mic stops JARVIS",
              took is not None and "Shutdown complete" in jarvis.output,
              seconds(took))

        mic("ok")

        jarvis = Jarvis("main frozen", directory)
        jarvis.wait_for("Main system started", 90)
        time.sleep(1)
        jarvis.send("\x03")
        check("main thread frozen in a driver: Ctrl+C is confirmed",
              jarvis.wait_for("Stopping...", 2) is not None)
        jarvis.send("\x03")
        took = jarvis.wait_exit(15)
        check("main thread frozen: second Ctrl+C quits at once",
              took is not None and took < 4, seconds(took))

        jarvis = Jarvis("cleanup hangs", directory)
        jarvis.wait_for("Main system started", 90)
        time.sleep(1)
        jarvis.send("\x03")
        took = jarvis.wait_exit(20)
        check("cleanup hangs: one Ctrl+C still quits",
              took is not None, seconds(took))

        time.sleep(0.5)
        left = subprocess.run(
            ["pgrep", "-f", path], capture_output=True, text=True
        ).stdout

        check("no arecord left running", not left, left)

    test_camera()
    test_speaker()

    print(f"\n{sum(results)}/{len(results)} checks passed")

    raise SystemExit(0 if all(results) else 1)


def test_camera():
    """Real camera loop with a fake VideoCapture."""

    import threading

    import cv2
    import numpy as np

    import camera

    opened = []
    plugged = threading.Event()
    plugged.set()
    crash = threading.Event()

    class Capture:
        def read(self):
            if plugged.is_set():
                time.sleep(0.03)
                return True, np.zeros((480, 640, 3), np.uint8)
            return False, None

        def release(self):
            pass

    class Detector:
        def setInputSize(self, size):
            pass

        def detect(self, frame):
            if crash.is_set():
                crash.clear()
                raise cv2.error("bad frame")
            return None, None

    def open_camera():
        if not plugged.is_set():
            return None
        opened.append(time.monotonic())
        return Capture()

    camera.create_models = lambda: (Detector(), None)
    camera.load_faces = lambda: None
    camera.open_camera = open_camera

    def wait(condition, timeout=5):
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            if condition():
                return time.monotonic() - started
            time.sleep(0.01)
        return None

    thread = threading.Thread(target=camera.start_face_detection, daemon=True)
    thread.start()

    wait(camera.is_camera_ready)

    plugged.clear()
    took = wait(lambda: not camera.is_camera_ready())
    check("camera: loss is noticed", took is not None, seconds(took))

    plugged.set()
    took = wait(camera.is_camera_ready)
    check("camera: reconnects once it is back",
          took is not None and took < 1, seconds(took))

    count = len(opened)
    crash.set()
    took = wait(lambda: len(opened) > count and camera.is_camera_ready())
    check("camera: an unexpected error restarts it", took is not None,
          seconds(took))

    camera.stop_face_detection()
    thread.join(timeout=3)
    check("camera: still stops", not thread.is_alive())


def test_speaker():
    """A sound card that stops asking for audio."""

    import numpy as np

    import tts

    class DeadStream:
        latency = 0.0

        def __init__(self, **_):
            pass

        def start(self):
            pass

        def abort(self):
            time.sleep(60)

        close = start

    class Voice:
        class config:
            sample_rate = 22050

        def synthesize(self, text):
            class Chunk:
                audio_float_array = np.zeros(1000, np.float32)
            yield Chunk

    tts.sd.OutputStream = DeadStream

    engine = tts.TTSEngine(Voice())

    started = time.monotonic()
    engine.speak("Hello.")
    took = time.monotonic() - started

    check("speaker dead: speak() returns", took < 5, seconds(took))


if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if len(sys.argv) > 1:
        child(sys.argv[1])
    else:
        main()
