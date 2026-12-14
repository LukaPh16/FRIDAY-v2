"""
Test for the live camera view: synthetic frames, fake faces and fake
objects, a real server on 127.0.0.1. No camera or models needed.

Run: python test_stream.py
"""

import base64
import contextlib
import http.client
import io
import socket
import threading
import time

import cv2
import numpy as np

import objects
import stream

WIDTH, HEIGHT = 640, 480

# A white square on the left of the unmirrored frame.
SQUARE = (40, 200, 80, 60)

# As camera.py reports them: on the mirrored frame.
FACES = [
    {"name": "Luka", "recognized": True, "similarity": 0.71,
     "bbox": (400, 100, 100, 120)},
    {"name": "Unknown", "recognized": False, "similarity": 0.12,
     "bbox": (250, 300, 60, 70)},
]

# As objects.py reports them: on the unmirrored frame.
OBJECTS = [{"label": "cup", "confidence": 0.83, "box": SQUARE,
            "time": 0.0}]

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def make_frame():
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    x, y, w, h = SQUARE
    frame[y:y + h, x:x + w] = 255
    return frame


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def is_jpeg(data):
    if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
        return False

    image = decode(data)

    return image is not None and image.shape == (HEIGHT, WIDTH, 3)


def is_color(pixel, color):
    """Same color, allowing for JPEG losses."""

    return np.abs(pixel.astype(int) - np.array(color)).max() < 90


def get(path, auth=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

    headers = {}

    if auth:
        headers["Authorization"] = (
            "Basic " + base64.b64encode(auth.encode()).decode()
        )

    connection.request("GET", path, headers=headers)
    response = connection.getresponse()

    return connection, response


def fetch(path, auth=None):
    connection, response = get(path, auth)
    body = response.read()
    connection.close()

    return response, body


def read_part(response):
    """One multipart part: (frame id, jpeg, what follows it)."""

    headers = {}

    while True:
        line = response.readline().strip()

        if not line:
            break

        key, _, value = line.decode().partition(": ")
        headers[key] = value

    jpeg = response.read(int(headers["Content-Length"]))

    return int(headers["X-Frame-Id"]), jpeg, response.read(11)


def wait_until(condition, timeout=3.0):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)

    return False


def test_box_math():
    size = objects.input_width, objects.input_height

    objects.input_width, objects.input_height = 640, 640
    check("YOLO 640x640 -> 640x480: only y scales",
          objects.scale_box(100, 320, 64, 160, 640, 480)
          == (100, 240, 64, 120))

    objects.input_width, objects.input_height = 320, 640
    check("YOLO 320x640 -> 1280x720: x and y scale separately",
          objects.scale_box(80, 320, 40, 64, 1280, 720)
          == (320, 360, 160, 72))

    objects.input_width, objects.input_height = size

    box = (40, 200, 80, 60)
    flipped = (520, 200, 80, 60)

    check("face box kept when mirrored",
          stream.face_box(box, 640, True) == box)
    check("face box flipped when not mirrored",
          stream.face_box(box, 640, False) == flipped)
    check("object box flipped when mirrored",
          stream.object_box(box, 640, True) == flipped)
    check("object box kept when not mirrored",
          stream.object_box(box, 640, False) == box)


class FakeSession:
    def __init__(self, output):
        self.output = output

    def run(self, *_):
        return [self.output]


def test_yolo_outputs():
    """Both model output formats through the real detection code."""

    frame = np.zeros((480, 640, 3), np.uint8)
    cup = objects.COCO_CLASSES.index("cup")
    expected = (100, 150, 200, 75)  # 640x640 box 100,200 200x100

    raw = np.zeros((1, 84, 10), np.float32)
    raw[0, :4, 3] = (200, 250, 200, 100)  # center x, y, w, h
    raw[0, 4 + cup, 3] = 0.9

    with_nms = np.array(
        [[[100, 200, 300, 300, 0.9, cup],
          [0, 0, 5, 5, 0.1, cup]]], np.float32
    )

    for name, output in (("raw", raw), ("built-in NMS", with_nms)):

        objects.session = FakeSession(output)

        found = objects.detect_object_boxes(frame)

        check(f"{name} output: box in frame pixels",
              len(found) == 1 and found[0]["box"] == expected, found)
        check(f"{name} output: counting unchanged",
              objects.count_objects(objects.detect_objects(frame))
              == {"cup": 1})

    objects.session = None

    objects.object_detections = found
    objects.object_counts_time = time.monotonic()
    fresh = objects.get_object_detections()
    objects.object_counts_time -= objects.MAX_RESULT_AGE + 0.1

    check("detections expire with the counts",
          fresh == found and objects.get_object_detections() == [])


def test_rendering():
    """The drawn boxes land on the right pixels in both modes."""

    frame = make_frame()
    original = frame.copy()

    for mirror in (True, False):

        stream.STREAM_MIRROR = mirror

        image = stream.render_frame(frame, time.monotonic(), True)
        plain = stream.render_frame(frame, time.monotonic(), False)

        # Bottom right corners, away from the labels.
        square_right = 600 if mirror else 120
        face_right = 500 if mirror else 240
        unknown_right = 310 if mirror else 390

        check(f"mirror={mirror}: blue box around the object",
              is_color(image[260, square_right], stream.BLUE)
              and plain[230, square_right - 40].min() == 255)
        check(f"mirror={mirror}: green known face, red unknown face",
              is_color(image[220, face_right], stream.GREEN)
              and is_color(image[370, unknown_right], stream.RED))

    stream.STREAM_MIRROR = True

    check("source frame is never drawn on", (frame == original).all())


def moving_scene(position, phone_size=(80, 150)):
    """
    Returns a function t -> frame: a mostly blank phone whose left edge
    is at position(t), in front of a busy background.
    """

    random = np.random.default_rng(1)

    background = cv2.resize(
        random.integers(0, 255, (48, 64, 3), np.uint8), (WIDTH, HEIGHT),
        interpolation=cv2.INTER_CUBIC
    )

    w, h = phone_size
    phone = np.full((h, w, 3), 25, np.uint8)
    cv2.rectangle(phone, (3, 3), (w - 4, h - 4), (90, 90, 90), 2)
    cv2.circle(phone, (18, 20), 8, (200, 200, 200), 2)
    cv2.putText(phone, "12:30", (14, 75), stream.FONT, 0.5, (230,) * 3, 1)

    def frame(t):
        image = background.copy()
        x = int(round(position(t)))
        image[150:150 + h, x:x + w] = phone

        # Camera noise.
        noise = random.normal(0, 4, image.shape)

        return np.clip(image + noise, 0, 255).astype(np.uint8)

    return frame


def simulate_objects(position, seconds=4.0, yolo_time=0.13):
    """
    ObjectTracker at 15 fps, with YOLO 3 times per second and results
    that arrive late. Returns (raw x, drawn x, true x) per frame.
    """

    scene = moving_scene(position)
    tracker = stream.ObjectTracker()

    rows = []
    running = None
    latest = []
    next_detection = 0.0

    for i in range(int(seconds * 15)):
        t = i / 15

        if running and t >= running["time"] + yolo_time:
            latest, running = [running], None

        if t >= next_detection - 1e-9:
            running = {"box": (round(position(t)), 150, 80, 150),
                       "label": "cell phone", "time": t}
            next_detection += 1 / 3

        drawn = tracker.update(latest, scene(t), t)

        if drawn:
            rows.append((latest[0]["box"][0], drawn[0][1][0], position(t)))

    return np.array(rows, float)


def test_object_tracking():

    def follow(name, position, limit):
        raw, drawn, true = simulate_objects(position).T

        before = np.abs(raw - true)
        after = np.abs(drawn - true)

        check(f"object tracking: {name}",
              after.mean() <= limit and after.max() <= limit * 3,
              f"average distance {before.mean():.0f} -> "
              f"{after.mean():.1f} px, worst {before.max():.0f} -> "
              f"{after.max():.0f} px")

    follow("phone moved side to side",
           lambda t: 280 + 150 * np.sin(1.5 * t), 5)
    follow("phone moved fast",
           lambda t: 280 + 200 * np.sin(3 * t), 8)
    follow("sudden stop, no overshoot",
           lambda t: 100 + 250 * min(t, 1.5), 5)
    follow("phone held still", lambda t: 280, 1.5)

    frame = moving_scene(lambda t: 280)(0)

    def cup(x, taken, label="cup"):
        return {"box": (x, 100, 50, 50), "label": label, "time": taken}

    tracker = stream.ObjectTracker()

    def update(items, now):
        return [
            (item["label"], round(box[0] / 10) * 10)
            for item, box in tracker.update(items, frame, now)
        ]

    check("first detection is drawn in place",
          update([cup(100, 9.9), cup(400, 9.9)], 10.0)
          == [("cup", 100), ("cup", 400)])
    check("a missed detection doesn't blink",
          update([cup(100, 10.2)], 10.3) == [("cup", 100), ("cup", 400)])
    update([cup(100, 10.5)], 10.6)
    check("a box that is gone disappears",
          update([cup(100, 10.5)], 10.9) == [("cup", 100)])
    check("a different label is a new box, not a moved one",
          ("book", 130) in update([cup(130, 11.0, "book")], 11.1))
    check("no gliding from old positions after a pause",
          update([cup(200, 19.9)], 20.0) == [("cup", 200)])
    check("no objects, no boxes",
          stream.ObjectTracker().update([], frame, 1.0) == [])


def simulate_faces(position, seconds=4.0):
    """BoxSmoother for faces at 15 fps, 10 detections per second."""

    like = stream.face_smoother
    smoother = stream.BoxSmoother(like.glide, like.predict, like.hold)

    rows = []
    detected = None
    next_detection = 0.0

    for i in range(int(seconds * 15)):
        t = i / 15

        if t >= next_detection - 1e-9:
            detected = {"bbox": (round(position(t)), 100, 100, 100)}
            next_detection += 0.1

        [(_, box)] = smoother.update([detected], "bbox", 1000 + t)
        rows.append((detected["bbox"][0], box[0], position(t)))

    return np.array(rows, float)


def test_face_smoothing():

    raw, smooth, true = simulate_faces(
        lambda t: 300 + 150 * np.sin(1.5 * t)
    )[15:].T

    raw_jump = np.abs(np.diff(raw)).max()
    jump = np.abs(np.diff(smooth)).max()

    check("faces: moving box makes smaller jumps",
          jump < raw_jump * 0.75,
          f"largest step {raw_jump:.0f} -> {jump:.0f} px")
    check("faces: box stays close",
          np.abs(smooth - true).mean() <= 10,
          f"average distance {np.abs(smooth - true).mean():.0f} px")

    smooth = simulate_faces(lambda t: 100 + 150 * min(t, 1))[:, 1]

    check("faces: settles after a sudden stop",
          abs(smooth[-1] - 250) <= 1 and smooth.max() <= 250 + 30,
          f"overshoot {smooth.max() - 250:.0f} px")


def test_server():
    response, body = fetch("/")
    check("/ is the HTML page",
          response.status == 200 and b"/stream.mjpg?overlay=1" in body)

    _, body = fetch("/?overlay=0")
    check("/?overlay=0 switches the page's stream",
          b"/stream.mjpg?overlay=0" in body)

    check("unknown path is 404", fetch("/x")[0].status == 404)

    check("nothing encoded without viewers",
          stream.encode_stats["frames"] == 0)

    response, with_overlay = fetch("/snapshot.jpg?overlay=1")
    check("/snapshot.jpg is a valid JPEG",
          response.status == 200 and is_jpeg(with_overlay),
          f"{len(with_overlay)} bytes")

    _, without = fetch("/snapshot.jpg?overlay=0")
    check("overlay=1 draws boxes, overlay=0 doesn't",
          is_color(decode(with_overlay)[220, 500], stream.GREEN)
          and decode(without)[220, 500].max() < 30)

    connection, response = get("/stream.mjpg")
    check("stream content type",
          response.getheader("Content-Type")
          == "multipart/x-mixed-replace; boundary=frame")

    first = response.read(9)
    parts = [read_part(response) for _ in range(5)]
    ids = [part[0] for part in parts]

    check("first 5 stream parts are valid JPEGs",
          first == b"--frame\r\n" and all(is_jpeg(p[1]) for p in parts))
    check("boundary directly follows each image",
          all(p[2] == b"\r\n--frame\r\n" for p in parts))
    check("frame ids always increase", ids == sorted(set(ids)), ids)

    connection.close()
    response.close()

    check("viewer count returns to 0 after disconnect",
          wait_until(lambda: not stream.has_viewers()))


def test_shared_encoding():
    """Three viewers at once must not cost three encodes."""

    viewers = [get("/stream.mjpg") for _ in range(3)]

    wait_until(lambda: stream.viewer_count == 3)

    frames = stream.current_frame_id
    encodes = stream.encode_stats["frames"]

    def watch(response):
        response.read(9)
        for _ in range(20):
            read_part(response)

    threads = [
        threading.Thread(target=watch, args=(response,))
        for _, response in viewers
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    frames = stream.current_frame_id - frames
    encodes = stream.encode_stats["frames"] - encodes

    check("3 viewers share one encode per frame",
          0 < encodes <= frames + 1, f"{frames} frames, {encodes} encodes")

    for connection, response in viewers:
        connection.close()
        response.close()

    wait_until(lambda: not stream.has_viewers())


def test_slow_viewer():
    """A viewer that stalls must skip to new frames, not get old ones."""

    global noisy

    # Big JPEGs, as a busy scene would give.
    noisy = True

    client = socket.socket()
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024)
    client.connect(("127.0.0.1", port))
    client.sendall(b"GET /stream.mjpg HTTP/1.0\r\n\r\n")

    time.sleep(3)

    stalled_at = stream.current_frame_id
    reader = client.makefile("rb")

    while reader.readline().strip():
        pass

    reader.readline()

    behind = [
        stream.current_frame_id - read_part(reader)[0]
        for _ in range(8)
    ]

    check("stalled viewer catches up instead of lagging",
          stalled_at > 30 and max(behind[4:]) <= 2,
          f"frames behind: {behind}")

    reader.close()
    client.close()
    noisy = False

    check("slow viewer is cleaned up",
          wait_until(lambda: not stream.has_viewers()))


def test_auth():
    stream.STREAM_PASSWORD = "secret"

    paths = ("/", "/snapshot.jpg", "/stream.mjpg", "/x")

    check("no password: 401 on every route",
          all(fetch(p)[0].status == 401 for p in paths))
    check("wrong password: 401 on every route",
          all(fetch(p, "jarvis:wrong")[0].status == 401 for p in paths))
    check("wrong user: 401",
          fetch("/", "admin:secret")[0].status == 401)
    check("browser is asked to log in",
          fetch("/")[0].getheader("WWW-Authenticate", "")
          .startswith("Basic "))

    response, body = fetch("/snapshot.jpg", "jarvis:secret")
    check("right password works", response.status == 200 and is_jpeg(body))

    output = io.StringIO()
    stream.STREAM_BIND = "0.0.0.0"

    with contextlib.redirect_stdout(output):
        stream._print_urls(8080)

    check("password is never printed", "secret" not in output.getvalue())

    stream.STREAM_PASSWORD = ""

    with contextlib.redirect_stdout(output):
        stream._print_urls(8080)

    check("0.0.0.0 without a password prints a warning",
          "WARNING" in output.getvalue())

    stream.STREAM_BIND = "127.0.0.1"


def test_usb_only():
    class OnUsb:
        server_address = ("192.168.55.1", 8080)

    def allowed(ip):
        return stream.StreamServer.verify_request(OnUsb, None, (ip, 1))

    check("USB address: only USB clients are accepted",
          allowed("192.168.55.100") and allowed("192.168.55.1")
          and not allowed("172.20.10.5") and not allowed("100.64.0.9"))


def test_bind_failure():
    """Port in use or missing address: a warning, not a crash."""

    running = stream.server

    for bind, used_port in (("127.0.0.1", port), ("203.0.113.1", 8080)):

        stream.STREAM_BIND, stream.STREAM_PORT = bind, used_port

        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            started = stream.start_stream_server()

        check(f"cannot bind {bind}: warns and continues",
              started is False and "WARNING" in output.getvalue()
              and stream.server is running)


def feed():
    """Stand-in for the camera thread, at 30 fps."""

    while not feeding_done.is_set():
        frame = make_frame()

        if noisy:
            cv2.randu(frame, 0, 255)

        stream.publish_frame(frame)
        feeding_done.wait(1 / 30)


noisy = False
feeding_done = threading.Event()

if __name__ == "__main__":

    test_box_math()
    test_yolo_outputs()

    stream.get_faces = lambda: FACES
    stream.get_objects = lambda: OBJECTS

    test_rendering()
    test_object_tracking()
    test_face_smoothing()

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    # Fixed settings, whatever config.py says.
    stream.STREAM_BIND = "127.0.0.1"
    stream.STREAM_PORT = port
    stream.STREAM_PASSWORD = ""
    stream.STREAM_OVERLAY = True

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()

    # Anything the server prints to stderr is a stack trace.
    errors = io.StringIO()

    with contextlib.redirect_stderr(errors):

        started = stream.start_stream_server(
            lambda: FACES, lambda: OBJECTS, lambda: "TALK"
        )
        check("server starts", started)

        test_server()
        test_shared_encoding()
        test_slow_viewer()
        test_auth()
        test_usb_only()

        connection, response = get("/stream.mjpg")
        wait_until(stream.has_viewers)

        test_bind_failure()

        began = time.monotonic()
        stream.stop_stream_server()

        check("stop disconnects viewers promptly",
              wait_until(lambda: not stream.has_viewers())
              and time.monotonic() - began < 2)

    feeding_done.set()
    feeder.join()

    check("no stack traces", not errors.getvalue(), errors.getvalue())

    print(f"\n{sum(results)}/{len(results)} checks passed")

    raise SystemExit(0 if all(results) else 1)
