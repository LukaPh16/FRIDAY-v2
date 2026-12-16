"""Runs on the laptop, not the Jetson.

Waits for JARVIS's live camera view and opens it in the browser as
soon as JARVIS starts. Keeps running: every time JARVIS is started
again, the view opens again. Only uses the Python standard library.

    python open_camera_view.py                    (USB-C cable)
    python open_camera_view.py http://IP:8080     (Wi-Fi/Tailscale)

See README, "Open the camera view automatically", to start it when
you log in to the laptop.
"""

import sys
import time
import urllib.error
import urllib.request
import webbrowser

DEFAULT_URL = "http://192.168.55.1:8080"

# Seconds between checks.
CHECK_EVERY = 1.0

# How long one check may take. Short, so a missing USB network
# doesn't hang the loop.
TIMEOUT = 1.5


def is_up(url):
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT):
            return True
    except urllib.error.HTTPError:
        # Any HTTP answer (e.g. 401 when a password is set) means the
        # server is running.
        return True
    except (OSError, ValueError):
        return False


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    url = url.rstrip("/")

    print(f"Waiting for JARVIS camera view at {url} (Ctrl+C to stop)")

    was_up = False

    while True:
        up = is_up(url)

        if up and not was_up:
            print(f"JARVIS is up, opening {url}")
            webbrowser.open(url)
        elif was_up and not up:
            print("JARVIS stopped, waiting for it to start again")

        was_up = up
        time.sleep(CHECK_EVERY)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
