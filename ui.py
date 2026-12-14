"""
Terminal layout, so nothing overwrites anything else:

    log             everything printed, scrolls
    ------------
    Mic     ...     one fixed row per status value
    Camera  ...
    State   ...
    ------------
    Type >  ...     text input

Other modules keep using print(). While the layout is running, all
output (also from C libraries such as ALSA) goes through a pipe into
the log area. If JARVIS isn't run in a terminal (e.g. output goes to a
file), there is no layout and no text input, only normal printing.
"""

import atexit
import codecs
import os
import re
import select
import sys
import termios
import threading
import time
import tty

from collections import deque

# Status rows, in order: key used with set_status() -> label.
STATUS_ROWS = {
    "mic": "Mic",
    "camera": "Camera",
    "state": "State",
}

PROMPT = "Type > "

# Two separators and the input row, plus the status rows.
PANEL_HEIGHT = len(STATUS_ROWS) + 3

# Below this terminal height only the log is shown.
MIN_ROWS = PANEL_HEIGHT + 3

# Seconds between redraws of the status rows.
REFRESH = 0.1

# Log lines kept for redrawing after the window is resized.
LOG_LINES = 500

# Escape sequences other than colors would move the cursor out of the
# log area.
_ESCAPES = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*\x07?|.)")
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1a\x1c-\x1f\x7f]")

# A complete key sequence, e.g. arrow left = ESC [ D.
_KEY = re.compile(r"\x1b(?:\[[0-9;]*[A-Za-z~]|O[A-Za-z])")


def clean_line(line):
    """Make one line of output safe to show in the log area."""

    # "\r" redraws a line (progress bars): keep the last version.
    line = line.rstrip("\r").rsplit("\r", 1)[-1]

    line = _ESCAPES.sub(
        lambda m: m.group(0) if re.fullmatch(r"\x1b\[[0-9;]*m", m.group(0))
        else "",
        line
    )

    return _CONTROLS.sub("", line)


class LineEditor:
    """The text being typed. feed() returns the lines that were sent."""

    def __init__(self):

        self.text = ""
        self.cursor = 0
        self.pending = ""

        self.history = deque(maxlen=50)
        self.history_index = 0

    def set_text(self, text):

        self.text = text
        self.cursor = len(text)

    def feed(self, data):

        self.pending += data

        sent = []

        while self.pending:

            if self.pending[0] == "\x1b":

                match = _KEY.match(self.pending)

                if match is None:

                    # The rest of the sequence may still be coming.
                    if len(self.pending) < 8:
                        break

                    self.pending = self.pending[1:]
                    continue

                self.pending = self.pending[match.end():]
                self.special_key(match.group(0))
                continue

            char = self.pending[0]
            self.pending = self.pending[1:]

            if char in "\r\n":

                line = self.text.strip()

                if line:
                    sent.append(line)
                    self.history.append(line)

                self.history_index = len(self.history)
                self.set_text("")

            else:
                self.key(char)

        return sent

    def drop_escape(self):
        """A lone Esc press: nothing followed it."""

        self.pending = ""

    def key(self, char):

        before = self.text[:self.cursor]
        after = self.text[self.cursor:]

        if char in "\x7f\x08":        # Backspace
            before = before[:-1]
        elif char == "\x15":          # Ctrl+U: clear to the start
            before = ""
        elif char == "\x17":          # Ctrl+W: delete a word
            before = re.sub(r"\S+\s*$", "", before)
        elif char == "\x01":          # Ctrl+A
            self.cursor = 0
            return
        elif char == "\x05":          # Ctrl+E
            self.cursor = len(self.text)
            return
        elif char == "\t":
            before += " "
        elif char.isprintable():
            before += char

        self.text = before + after
        self.cursor = len(before)

    def special_key(self, sequence):

        name = sequence[2:]

        if name == "D":
            self.cursor = max(0, self.cursor - 1)
        elif name == "C":
            self.cursor = min(len(self.text), self.cursor + 1)
        elif name in ("H", "1~", "7~"):
            self.cursor = 0
        elif name in ("F", "4~", "8~"):
            self.cursor = len(self.text)
        elif name == "3~":            # Delete
            self.text = (
                self.text[:self.cursor] + self.text[self.cursor + 1:]
            )
        elif name == "A":
            self.browse_history(-1)
        elif name == "B":
            self.browse_history(1)

    def browse_history(self, step):

        index = self.history_index + step

        if 0 <= index < len(self.history):
            self.history_index = index
            self.set_text(self.history[index])

        elif index >= len(self.history):
            self.history_index = len(self.history)
            self.set_text("")


class TerminalUI:

    def __init__(self):

        self.active = False

        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.status = {}
        self.dirty = False

        self.editor = LineEditor()
        self.typed = deque()

        self.log = deque(maxlen=LOG_LINES)

        self.size = None
        self.terminal = None
        self.saved_fds = {}
        self.saved_termios = None
        self.threads = []

    # Starting and stopping

    def start(self):
        """Returns False (and changes nothing) without a terminal."""

        if self.active:
            return True

        if (
            not sys.stdin.isatty()
            or not sys.stdout.isatty()
            or os.environ.get("TERM", "dumb") == "dumb"
        ):
            return False

        sys.stdout.flush()
        sys.stderr.flush()

        self.saved_termios = termios.tcgetattr(0)
        self.terminal = os.dup(1)
        self.stop_event.clear()

        # Keys arrive one by one and aren't echoed. Ctrl+C still works.
        tty.setcbreak(0, termios.TCSANOW)

        # Ctrl+Z would leave the shell with this layout: turn it off.
        settings = termios.tcgetattr(0)
        settings[6][termios.VSUSP] = b"\x00"
        termios.tcsetattr(0, termios.TCSANOW, settings)

        read_end, write_end = os.pipe()

        # stderr stays separate if it was sent to a file.
        for fd in (1, 2):
            if os.isatty(fd):
                self.saved_fds[fd] = os.dup(fd)
                os.dup2(write_end, fd)

        os.close(write_end)

        # Scroll what's on the screen up, out of the panel's way.
        self.size = os.get_terminal_size(self.terminal)
        self.write("\n" * PANEL_HEIGHT)
        self.set_region()
        self.draw_panel()

        self.active = True

        atexit.register(self.close)

        self.threads = [
            threading.Thread(
                target=self.read_output, args=(read_end,), daemon=True
            ),
            threading.Thread(target=self.run, daemon=True),
        ]

        for thread in self.threads:
            thread.start()

        return True

    def close(self):
        """Give the terminal back as it was."""

        if not self.active:
            return

        sys.stdout.flush()
        sys.stderr.flush()

        # Closes the write end of the pipe, so read_output() shows
        # what's left and ends.
        for fd, saved in self.saved_fds.items():
            os.dup2(saved, fd)
            os.close(saved)

        self.saved_fds = {}

        self.stop_event.set()

        for thread in self.threads:
            thread.join(timeout=1)

        with self.lock:

            self.active = False

            rows = self.size.lines
            top = rows - PANEL_HEIGHT + 1 if self.has_panel() else rows

            # Full scroll area again, panel erased.
            self.write(f"\x1b[r\x1b[{top};1H\x1b[J\x1b[?7h\x1b[?25h")

            if not self.has_panel():
                self.write("\n")

            termios.tcsetattr(0, termios.TCSADRAIN, self.saved_termios)

        atexit.unregister(self.close)

    # Used by the other modules

    def set_status(self, key, text):

        with self.lock:

            if self.status.get(key) != text:
                self.status[key] = text
                self.dirty = True

    def has_text(self):

        return bool(self.typed)

    def get_text(self):
        """The next typed line, or None."""

        return self.typed.popleft() if self.typed else None

    # Threads

    def read_output(self, read_end):
        """Move everything printed into the log area."""

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        partial = ""

        while True:

            data = os.read(read_end, 65536)

            partial += decoder.decode(data, final=not data)

            *lines, partial = partial.split("\n")

            if not data and partial:
                lines.append(partial)

            self.add_log(lines)

            if not data:
                break

        os.close(read_end)

    def run(self):
        """Read the keyboard and refresh the status rows."""

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        next_refresh = 0.0

        while not self.stop_event.is_set():

            ready, _, _ = select.select([0], [], [], REFRESH)

            if ready:

                try:
                    data = os.read(0, 1024)
                except OSError:
                    data = b""

                # The terminal is gone.
                if not data:
                    return

                with self.lock:
                    self.typed.extend(self.editor.feed(decoder.decode(data)))
                    self.draw_input()

            elif self.editor.pending:
                self.editor.drop_escape()

            now = time.monotonic()

            if now < next_refresh:
                continue

            next_refresh = now + REFRESH

            with self.lock:

                if os.get_terminal_size(self.terminal) != self.size:
                    self.redraw()

                elif self.dirty:
                    self.draw_status()

    # Drawing. Callers hold the lock.

    def write(self, text):

        data = text.encode("utf-8", "replace")

        try:
            while data:
                data = data[os.write(self.terminal, data):]
        except OSError:
            # The terminal was closed; JARVIS keeps running.
            pass

    def has_panel(self):

        return self.size.lines >= MIN_ROWS

    def log_rows(self):

        if self.has_panel():
            return self.size.lines - PANEL_HEIGHT

        return self.size.lines

    def set_region(self):

        # Only rows 1..log_rows() scroll from now on.
        self.write(f"\x1b[1;{self.log_rows()}r")

    def log_text(self, lines):

        # Start every line by scrolling the log area up by one.
        # \x1b[0m: a color left on must not spread.
        return f"\x1b[{self.log_rows()};1H" + "".join(
            f"\n\r{line}\x1b[0m" for line in lines
        )

    def add_log(self, lines):

        lines = [clean_line(line) for line in lines]

        # Blank lines were only used to get away from the line that
        # kept being overwritten.
        lines = [line for line in lines if line.strip()]

        if not lines:
            return

        with self.lock:
            self.log.extend(lines)
            self.write(
                "\x1b[?25l" + self.log_text(lines) + self.input_text()
            )

    def row_text(self, row, text):

        # \x1b[?7l: too long text is cut off instead of wrapping.
        return f"\x1b[{row};1H\x1b[?7l\x1b[2K{text}\x1b[?7h"

    def status_text(self):

        if not self.has_panel():
            return ""

        first = self.log_rows() + 2
        output = ""

        for i, (key, label) in enumerate(STATUS_ROWS.items()):
            output += self.row_text(
                first + i, f"{label:<8}{self.status.get(key, '-')}"
            )

        return output

    def input_text(self):
        """The input row; also puts the cursor back there."""

        if not self.has_panel():
            return f"\x1b[{self.size.lines};1H\x1b[?25h"

        editor = self.editor

        # Scroll sideways if the text is wider than the window.
        width = max(1, self.size.columns - len(PROMPT) - 1)
        start = max(0, editor.cursor - width)
        visible = editor.text[start:start + width]
        column = len(PROMPT) + editor.cursor - start + 1

        return (
            self.row_text(self.size.lines, PROMPT + visible)
            + f"\x1b[{self.size.lines};{column}H\x1b[?25h"
        )

    def draw_status(self):

        self.dirty = False
        self.write("\x1b[?25l" + self.status_text() + self.input_text())

    def draw_input(self):

        self.write(self.input_text())

    def draw_panel(self):

        output = "\x1b[?25l"

        if self.has_panel():

            line = "─" * self.size.columns

            output += self.row_text(self.log_rows() + 1, line)
            output += self.row_text(self.size.lines - 1, line)

        self.dirty = False
        self.write(output + self.status_text() + self.input_text())

    def redraw(self):
        """Draw everything again after the window was resized."""

        self.size = os.get_terminal_size(self.terminal)

        self.write("\x1b[?25l\x1b[r\x1b[2J")
        self.set_region()
        self.write(self.log_text(list(self.log)[-self.log_rows():]))
        self.draw_panel()


ui = TerminalUI()


def show_mic_level(db, threshold):

    # 30-90 dB as a bar of 20 characters.
    filled = int(min(max((db - 30) / 60, 0), 1) * 20)

    ui.set_status(
        "mic",
        f"{db:6.1f} dB [{'#' * filled:<20}] listens above {threshold}"
    )
