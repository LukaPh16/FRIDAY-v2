import glob
import time

import serial

from config import NAME, ARDUINO_PORT, ARDUINO_BAUD
from ui import ui

# Seconds between attempts to reopen the Arduino after it is lost.
RECONNECT_DELAY = 5.0


def _candidate_ports(preferred):

    # The configured port first, then any Arduino by its permanent
    # by-id name, then any ttyACM device (the number can change after
    # a USB reconnect).
    ports = [preferred]

    ports += sorted(glob.glob("/dev/serial/by-id/*Arduino*"))
    ports += sorted(glob.glob("/dev/ttyACM*"))

    unique = []

    for port in ports:
        if port not in unique:
            unique.append(port)

    return unique


class Arduino:

    def __init__(self, port=ARDUINO_PORT, baud=ARDUINO_BAUD):

        self.port = port
        self.baud = baud
        self.serial = None
        self.mode = None
        self.last_attempt = 0.0

        # A missing Arduino at startup is still an error, as before.
        self._open(port)

        print(f"[{NAME}] Connected to Arduino on {port}.")

    def _open(self, port):

        self.serial = serial.Serial(
            port,
            self.baud,
            timeout=1,
            write_timeout=1
        )

        # Opening the port resets the Uno; wait for it to boot.
        time.sleep(2)

    def _reconnect(self):

        now = time.monotonic()

        if now - self.last_attempt < RECONNECT_DELAY:
            return False

        self.last_attempt = now

        for port in _candidate_ports(self.port):

            try:
                self._open(port)

            except Exception:
                self.serial = None
                continue

            print(f"[{NAME}] Reconnected to Arduino on {port}.")

            return True

        return False

    def _drop(self):

        try:
            if self.serial is not None:
                self.serial.close()
        except Exception:
            pass

        self.serial = None

    def send(self, command):

        self.serial.write(
            (command + "\n").encode()
        )

    def set_mode(self, mode):

        if mode != self.mode:
            print(f"\n[{NAME}] LED: {mode}")

        self.mode = mode

        ui.set_status("state", mode)

        if self.serial is None and not self._reconnect():
            return

        try:

            self.send(mode)

        except Exception as e:

            print(f"[{NAME}] Arduino error:", e)

            # Lost (unplugged or re-enumerated). Try again right away
            # once; after that, every RECONNECT_DELAY seconds.
            self._drop()

            self.last_attempt = 0.0

            if self._reconnect():

                try:
                    self.send(mode)
                except Exception as e2:
                    print(f"[{NAME}] Arduino error:", e2)
                    self._drop()

    @property
    def is_open(self):

        return self.serial is not None and self.serial.is_open

    def close(self):

        if self.serial is None:
            return

        try:
            # Make sure the last command (OFF) is sent.
            self.serial.flush()
        finally:
            self.serial.close()
            self.serial = None
