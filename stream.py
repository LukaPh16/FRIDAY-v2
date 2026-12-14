"""
Live camera view in the browser (MJPEG over HTTP).

camera.py hands over every frame it reads with publish_frame(). Frames
are never queued: only the newest one is kept, and each viewer gets
whatever is newest when it is ready for another.
"""

import base64
import hmac
import ipaddress
import socket
import socketserver
import subprocess
import sys
import threading
import time

from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import cv2

from config import (
    NAME,
    STREAM_BIND,
    STREAM_PORT,
    STREAM_PASSWORD,
    STREAM_FPS,
    STREAM_JPEG_QUALITY,
    STREAM_OVERLAY,
    STREAM_MIRROR,
)

STREAM_USER = "jarvis"

# The Jetson's USB device mode network.
USB_NETWORK = ipaddress.ip_network("192.168.55.0/24")

# Kernel send buffer per viewer. Linux would otherwise let it grow to
# megabytes, which is seconds of old frames on a slow connection.
SEND_BUFFER = 64 * 1024

# Drop a viewer that accepts no data for this long (cable unplugged).
CLIENT_TIMEOUT = 5.0

# How long /snapshot.jpg waits for a fresh frame.
SNAPSHOT_TIMEOUT = 3.0

FRAME_INTERVAL = 1.0 / max(STREAM_FPS, 0.1)

# BGR
GREEN = (0, 200, 0)
RED = (0, 0, 255)
BLUE = (255, 120, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Guards everything in this block, and is notified on each new frame.
frame_condition = threading.Condition()
current_frame = None
current_frame_id = 0
frame_times = deque(maxlen=31)
next_publish = 0.0
viewer_count = 0
stopping = False

# Newest JPEG per overlay setting: {overlay: (frame id, bytes)}. The
# lock is held while encoding, so viewers wanting the same frame wait
# for that JPEG instead of encoding it again.
encode_locks = {False: threading.Lock(), True: threading.Lock()}
jpeg_cache = {False: (0, None), True: (0, None)}

# Encoded frames and total seconds spent (drawing included).
encode_stats = {"frames": 0, "seconds": 0.0}
stats_lock = threading.Lock()

# Where the overlay gets its data, set by start_stream_server().
get_faces = None
get_objects = None
get_state = None

server = None
server_thread = None


def has_viewers():
    """True while someone is watching (or fetching a snapshot)."""

    return viewer_count > 0


def publish_frame(frame):
    """
    Make an unmirrored BGR frame the newest one. The frame must not be
    modified afterwards.
    """

    global current_frame
    global current_frame_id
    global next_publish

    now = time.monotonic()

    with frame_condition:

        # Only matters when STREAM_FPS is below the camera loop's
        # speed. The slack keeps normal timing jitter from dropping
        # frames.
        if now < next_publish - FRAME_INTERVAL * 0.3:
            return

        next_publish = max(next_publish, now - FRAME_INTERVAL)
        next_publish += FRAME_INTERVAL

        current_frame = frame
        current_frame_id += 1
        frame_times.append(now)

        frame_condition.notify_all()


def measured_fps():
    """Frames per second over about the last two seconds."""

    with frame_condition:
        times = [t for t in frame_times if t > time.monotonic() - 2.0]

    if len(times) < 2:
        return 0.0

    return (len(times) - 1) / (times[-1] - times[0])


def wait_for_frame(last_id, timeout=None):
    """
    Wait for a frame newer than last_id. Returns (frame id, frame), or
    None on timeout or shutdown.
    """

    with frame_condition:

        ready = frame_condition.wait_for(
            lambda: stopping or current_frame_id > last_id,
            timeout
        )

        if stopping or not ready:
            return None

        return current_frame_id, current_frame


@contextmanager
def viewer():
    """Count a viewer for as long as the block runs."""

    global viewer_count

    with frame_condition:
        viewer_count += 1

    try:
        yield
    finally:
        with frame_condition:
            viewer_count -= 1


# ---------------------------------------------------------------- overlay

def mirror_box(box, frame_width):
    """Flip an (x, y, w, h) box horizontally."""

    x, y, w, h = box

    return frame_width - x - w, y, w, h


def face_box(box, frame_width, mirrored):
    """Faces are detected on the mirrored frame."""

    return box if mirrored else mirror_box(box, frame_width)


def object_box(box, frame_width, mirrored):
    """Objects are detected on the unmirrored frame."""

    return mirror_box(box, frame_width) if mirrored else box


def draw_text(image, text, x, y, color, scale=0.5):
    """Text with a dark outline, kept inside the top of the image."""

    position = (max(x, 2), max(y, 14))

    cv2.putText(image, text, position, FONT, scale, BLACK, 3)
    cv2.putText(image, text, position, FONT, scale, color, 1)


def draw_box(image, box, color, label, detail):
    """A box with a label and a smaller number next to it."""

    x, y, w, h = box

    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

    draw_text(image, label, x, y - 6, color)

    label_width = cv2.getTextSize(label, FONT, 0.5, 1)[0][0]

    draw_text(
        image, detail, max(x, 2) + label_width + 5, y - 6, color, 0.38
    )


def draw_overlay(image, mirrored):
    """Draw faces, objects and the status line onto image."""

    width = image.shape[1]

    for item in (get_objects() if get_objects else None) or []:
        draw_box(
            image,
            object_box(item["box"], width, mirrored),
            BLUE,
            item["label"],
            f"{item['confidence']:.2f}"
        )

    for face in get_faces() if get_faces else []:
        draw_box(
            image,
            face_box(face["bbox"], width, mirrored),
            GREEN if face["recognized"] else RED,
            face["name"],
            f"{face['similarity']:.2f}"
        )

    state = get_state() if get_state else None

    status = f"{measured_fps():.0f} fps"

    if state:
        status = f"{state}  {status}"

    draw_text(image, status, 8, 20, WHITE)


def render_frame(frame, overlay):
    """The image to send. Never draws on the frame passed in."""

    # cv2.flip returns a new array.
    if STREAM_MIRROR:
        image = cv2.flip(frame, 1)
    elif overlay:
        image = frame.copy()
    else:
        image = frame

    if overlay:
        draw_overlay(image, STREAM_MIRROR)

    return image


def get_jpeg(frame_id, frame, overlay):
    """
    JPEG of this frame, or of a newer one if another viewer already
    encoded it. Returns (frame id, bytes).
    """

    with encode_locks[overlay]:

        cached_id, cached = jpeg_cache[overlay]

        if cached_id >= frame_id:
            return cached_id, cached

        started = time.perf_counter()

        ok, buffer = cv2.imencode(
            ".jpg",
            render_frame(frame, overlay),
            [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY]
        )

        if not ok:
            raise RuntimeError("JPEG encoding failed")

        data = buffer.tobytes()

        with stats_lock:
            encode_stats["frames"] += 1
            encode_stats["seconds"] += time.perf_counter() - started

        jpeg_cache[overlay] = (frame_id, data)

        return frame_id, data


# ----------------------------------------------------------------- server

PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{name} camera</title>
<style>
html, body {{ margin: 0; height: 100%; background: #111; overflow: hidden }}
img {{ width: 100vw; height: 100vh; object-fit: contain; display: block }}
a {{ position: fixed; right: 12px; bottom: 10px; color: #aaa;
    font: 13px sans-serif; text-decoration: none }}
a:hover {{ color: #fff }}
</style>
</head>
<body>
<img src="/stream.mjpg?overlay={overlay}" alt="Camera stream"
 onerror="setTimeout(() => {{ this.src = this.src }}, 1000)">
<a href="/?overlay={other}">overlay {action}</a>
</body>
</html>
"""


class StreamHandler(BaseHTTPRequestHandler):

    # Socket timeout, for reads and writes.
    timeout = CLIENT_TIMEOUT

    # Sets TCP_NODELAY on the client socket.
    disable_nagle_algorithm = True

    def setup(self):

        self.request.setsockopt(
            socket.SOL_SOCKET, socket.SO_SNDBUF, SEND_BUFFER
        )

        super().setup()

    def log_message(self, *args):
        """No access log: it would garble JARVIS's console output."""

    def do_GET(self):

        if not self.authorized():
            self.send_response(401)
            self.send_header(
                "WWW-Authenticate", f'Basic realm="{NAME} camera"'
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        url = urlsplit(self.path)

        value = parse_qs(url.query).get("overlay", [""])[0]

        overlay = {"0": False, "1": True}.get(value, bool(STREAM_OVERLAY))

        if url.path == "/":
            self.send_page(overlay)
        elif url.path == "/stream.mjpg":
            self.send_stream(overlay)
        elif url.path == "/snapshot.jpg":
            self.send_snapshot(overlay)
        else:
            self.send_error(404)

    def authorized(self):

        if not STREAM_PASSWORD:
            return True

        scheme, _, encoded = self.headers.get(
            "Authorization", ""
        ).partition(" ")

        if scheme.lower() != "basic":
            return False

        try:
            given = base64.b64decode(encoded)
        except ValueError:
            return False

        expected = f"{STREAM_USER}:{STREAM_PASSWORD}".encode()

        return hmac.compare_digest(given, expected)

    def send_body(self, content_type, body):

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_page(self, overlay):

        page = PAGE.format(
            name=NAME,
            overlay=int(overlay),
            other=int(not overlay),
            action="off" if overlay else "on"
        )

        self.send_body("text/html; charset=utf-8", page.encode())

    def send_snapshot(self, overlay):

        # Counting as a viewer wakes the camera if it is paused, and
        # waiting for the next frame means never sending an old one.
        with viewer():

            newest = wait_for_frame(current_frame_id, SNAPSHOT_TIMEOUT)

            if newest is None:
                self.send_error(503, "No camera frame available")
                return

            _, jpeg = get_jpeg(*newest, overlay)

        self.send_body("image/jpeg", jpeg)

    def send_stream(self, overlay):

        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=frame"
        )
        self.end_headers()

        self.wfile.write(b"--frame\r\n")

        with viewer():

            # Start with the next frame: the current one may be old.
            last_id = current_frame_id

            while True:

                newest = wait_for_frame(last_id)

                if newest is None:
                    return

                last_id, jpeg = get_jpeg(*newest, overlay)

                # The boundary goes right after the image, not before
                # the next one: browsers show a part once they see
                # where it ends, so this saves a whole frame of delay.
                self.wfile.write(
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: %d\r\n"
                    b"X-Frame-Id: %d\r\n\r\n"
                    b"%b\r\n--frame\r\n" % (len(jpeg), last_id, jpeg)
                )
                self.wfile.flush()


class StreamServer(ThreadingHTTPServer):

    daemon_threads = True

    def server_bind(self):

        # HTTPServer.server_bind() also does a reverse DNS lookup,
        # which can hang for seconds without internet.
        socketserver.TCPServer.server_bind(self)

        self.server_name, self.server_port = self.server_address[:2]

    def verify_request(self, request, client_address):

        # Linux accepts packets for 192.168.55.1 on any interface, so
        # someone on the same Wi-Fi could reach the USB address by
        # adding a route to it. Only allow clients on the USB network.
        if ipaddress.ip_address(self.server_address[0]) in USB_NETWORK:
            return ipaddress.ip_address(client_address[0]) in USB_NETWORK

        return True

    def handle_error(self, request, client_address):

        error = sys.exc_info()[1]

        # The viewer closed the page or the cable was unplugged.
        if isinstance(error, (ConnectionError, TimeoutError)):
            return

        print(f"\n[{NAME}] Camera view error: {error}")


def _command_output(*command):

    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=2
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return []


def _print_urls(port):

    if STREAM_BIND != "0.0.0.0":
        print(f"[{NAME}] Camera view: http://{STREAM_BIND}:{port}")
        return

    print(f"[{NAME}] Camera view: http://192.168.55.1:{port} (USB-C cable)")

    tailscale = _command_output("tailscale", "ip", "-4")

    for ip in _command_output("hostname", "-I"):

        # Skip IPv6, USB, Tailscale (printed below) and Docker.
        if (
            ":" not in ip
            and ip not in tailscale
            and not ip.startswith(("192.168.55.", "172.17."))
        ):
            print(f"[{NAME}] Camera view: http://{ip}:{port} (Wi-Fi/LAN)")

    for ip in tailscale:
        print(f"[{NAME}] Camera view: http://{ip}:{port} (Tailscale)")

    if not STREAM_PASSWORD:
        print(
            f"[{NAME}] WARNING: the camera view has no password. Anyone "
            "on these networks can watch the camera. Set "
            "STREAM_PASSWORD in config.py."
        )


def start_stream_server(faces=None, objects=None, state=None):
    """
    Start serving in the background. Returns True on success; on
    failure prints a warning and JARVIS goes on without the stream.

    faces, objects and state are functions the overlay calls:
    camera.get_face_results, objects.get_object_detections, and one
    returning the current state ("SLEEP", "TALK", ...) or None.
    """

    global get_faces, get_objects, get_state
    global server, server_thread, stopping

    get_faces = faces
    get_objects = objects
    get_state = state

    try:
        server = StreamServer((STREAM_BIND, STREAM_PORT), StreamHandler)

    except (OSError, OverflowError) as error:
        print(
            f"[{NAME}] WARNING: camera view disabled, could not listen on "
            f"{STREAM_BIND}:{STREAM_PORT}: {error}"
        )

        if STREAM_BIND == "192.168.55.1":
            print(
                f"[{NAME}] The USB address only exists once the USB-C "
                f"cable has been plugged in. Plug it in and restart {NAME}."
            )

        return False

    stopping = False

    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True
    )

    server_thread.start()

    _print_urls(server.server_port)

    return True


def stop_stream_server():
    """Disconnect all viewers and stop serving."""

    global server, server_thread, stopping

    if server is None:
        return

    with frame_condition:
        stopping = True
        frame_condition.notify_all()

    server.shutdown()
    server.server_close()
    server_thread.join(timeout=2)

    server = None
    server_thread = None

    print(f"[{NAME}] Camera view stopped.")
