"""
Makes Ctrl+C always work.

Python only acts on Ctrl+C once the main thread gets back to Python
code, which never happens if it is stuck inside a driver or library
call (e.g. a USB device that died). A separate thread therefore also
gets every Ctrl+C: the first one shuts down normally, but if that takes
too long, or on a second Ctrl+C, the process is ended for real.
"""

import os
import signal
import threading

from config import NAME
from ui import ui

# Longest a normal shutdown may take, in seconds.
SHUTDOWN_TIMEOUT = 10.0

_deadline_started = threading.Event()


def install():
    """Call once from the main thread, before anything can block."""

    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)

    # The C signal handler writes here, whatever Python is doing.
    signal.set_wakeup_fd(write_end, warn_on_full_buffer=False)

    threading.Thread(target=_watch, args=(read_end,), daemon=True).start()


def start_deadline():
    """From now on the process ends within SHUTDOWN_TIMEOUT seconds."""

    if _deadline_started.is_set():
        return

    _deadline_started.set()

    timer = threading.Timer(
        SHUTDOWN_TIMEOUT, force_quit, args=("Shutdown is stuck",)
    )
    timer.daemon = True
    timer.start()


def force_quit(reason):

    def restore_terminal():
        print(f"[{NAME}] {reason}, quitting now.")
        ui.close()

    # Even this must not be able to hang.
    thread = threading.Thread(target=restore_terminal, daemon=True)
    thread.start()
    thread.join(timeout=3)

    os._exit(130)


def _watch(read_end):

    presses = 0

    while True:

        for number in os.read(read_end, 16):

            if number != signal.SIGINT:
                continue

            presses += 1

            if presses > 1:
                force_quit("Ctrl+C pressed again")

            print(
                f"\n[{NAME}] Stopping... "
                "(Ctrl+C again to quit immediately)"
            )

            start_deadline()
