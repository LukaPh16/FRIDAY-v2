import glob
import json
import os

# Seconds before OpenCV gives up on a frame that doesn't come (its
# default of 10 delays reconnecting). Must be set before it is loaded.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "3")

import cv2
import threading
import numpy as np
import time

from config import (
    NAME,
    CAMERA_DEVICE,
    CAMERA_FALLBACK_INDEXES,
    CAMERA_RECONNECT_FAILURES,
    CAMERA_RECONNECT_DELAY,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    STREAM_FPS,
)
from stream import has_viewers, publish_frame
from ui import ui

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DETECTOR_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "face_detection_yunet_2023mar.onnx"
)

RECOGNIZER_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "face_recognition_sface_2021dec.onnx"
)

DATABASE_FILE = os.path.join(BASE_DIR, "faces.json")

# Cap face detection so it doesn't hog the CPU that the voice (TTS) also
# needs. Uncapped, it runs at full camera speed and speech stutters
# (ALSA underruns).
FACE_DETECTION_FPS = 10

# A failed read that took this long (seconds) wasn't a hiccup: the
# camera is gone.
CAMERA_STALLED = 1.0

# OpenCV cosine similarity threshold.
FACE_THRESHOLD = 0.363

face_count = 0

# Detailed results for every detected face.
face_results = []

# Latest raw (unflipped) camera frame, shared with object detection.
latest_frame = None

known_faces = {}

# Protect data accessed by the camera and voice threads.
state_lock = threading.Lock()

# Signals the camera thread to stop.
camera_stop_event = threading.Event()

# Set while JARVIS is speaking. Face and object detection pause so
# the voice (TTS) gets the CPU; otherwise speech is generated slower than
# real time and lags. The last results are kept while paused.
vision_pause_event = threading.Event()


def stop_face_detection():
    """Request a clean shutdown of the camera thread."""
    camera_stop_event.set()
    print(f"[{NAME}] Camera shutdown requested.")

# Registration synchronization.
registration_lock = threading.Lock()
registration_event = threading.Event()

registration_request = None
registration_result = None

def create_models():
    """Load the YuNet detector and SFace recognizer."""

    for model_path in (DETECTOR_MODEL, RECOGNIZER_MODEL):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Missing face recognition model: {model_path}"
            )

    detector = cv2.FaceDetectorYN.create(
        DETECTOR_MODEL,
        "",
        (320, 320),
        0.8,
        0.3,
        5000
    )

    recognizer = cv2.FaceRecognizerSF.create(
        RECOGNIZER_MODEL,
        ""
    )

    print(f"[{NAME}] YuNet face detector loaded.")
    print(f"[{NAME}] SFace recognizer loaded.")

    return detector, recognizer

def load_faces():
    """Load registered face encodings from faces.json."""

    global known_faces

    if not os.path.exists(DATABASE_FILE):
        known_faces = {}
        print(f"[{NAME}] No saved faces found.")
        return

    try:
        with open(DATABASE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(
                "Face database must contain a JSON object."
            )

        known_faces = data

        print(
            f"[{NAME}] Loaded {len(known_faces)} registered people."
        )

    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"[{NAME}] Database error: {error}")
        known_faces = {}


def save_faces():
    """Save face encodings safely to disk."""

    temporary_file = DATABASE_FILE + ".tmp"

    try:
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(known_faces, file, indent=2)

        os.replace(temporary_file, DATABASE_FILE)

        print(f"[{NAME}] Face database saved.")
        return True

    except (OSError, TypeError, ValueError) as error:
        print(f"[{NAME}] Could not save database: {error}")

        if os.path.exists(temporary_file):
            try:
                os.remove(temporary_file)
            except OSError:
                pass

        return False

def identify_face(feature, recognizer):
    """
    Compare one detected face against all registered faces.

    Returns:
        (name, similarity)

    Unknown faces return ("Unknown", best_similarity).
    """

    best_name = "Unknown"
    best_similarity = -1.0

    for name, saved_features in known_faces.items():

        # Support both a list of encodings and a single encoding.
        if (
            isinstance(saved_features, list)
            and saved_features
            and isinstance(saved_features[0], (int, float))
        ):
            saved_features = [saved_features]

        for saved_feature in saved_features:

            try:
                saved_feature = np.asarray(
                    saved_feature,
                    dtype=np.float32
                ).reshape(1, -1)

                similarity = float(
                    recognizer.match(
                        feature,
                        saved_feature,
                        cv2.FaceRecognizerSF_FR_COSINE
                    )
                )

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_name = name

            except (ValueError, TypeError, cv2.error) as error:
                print(
                    f"[{NAME}] Could not compare saved face "
                    f"for {name}: {error}"
                )

    if best_similarity >= FACE_THRESHOLD:
        return best_name, best_similarity

    return "Unknown", best_similarity

def register_person_by_name(name, timeout=10):
    global registration_request
    global registration_result

    name = name.strip()

    if not name:
        return False, "No name was provided."

    with registration_lock:

        if registration_request is not None:
            return (
                False,
                "Another registration is already in progress."
            )

        registration_request = name
        registration_result = None
        registration_event.clear()

    print(f"[{NAME}] Waiting to register a face for {name}...")

    if not registration_event.wait(timeout):

        with registration_lock:
            if registration_request == name:
                registration_request = None

        return (
            False,
            "Registration timed out. Make sure exactly one face "
            "is visible and try again."
        )

    with registration_lock:
        result = registration_result

    if result is None:
        return False, "Face registration failed."

    return result


def process_registration(current_features):
    global registration_request
    global registration_result

    with registration_lock:
        requested_name = registration_request

    if requested_name is None:
        return

    # Register only when exactly one face is visible.
    if len(current_features) != 1:
        return

    feature = current_features[0]

    # Save the face encoding.
    known_faces.setdefault(requested_name, []).append(
        feature.flatten().astype(float).tolist()
    )

    if not save_faces():

        # Undo the addition if the database could not be saved.
        known_faces[requested_name].pop()

        if not known_faces[requested_name]:
            del known_faces[requested_name]

        with registration_lock:
            if registration_request == requested_name:
                registration_request = None
                registration_result = (
                    False,
                    "Could not save the face database."
                )
                registration_event.set()

        return

    with registration_lock:

        if registration_request == requested_name:
            registration_request = None
            registration_result = (True, requested_name)
            registration_event.set()

    print(f"[{NAME}] Registered {requested_name}.")

def get_face_count():
    with state_lock:
        return face_count


def get_face_results():

    with state_lock:
        return [
            result.copy()
            for result in face_results
        ]


def get_latest_frame():
    """Return a copy of the latest unflipped camera frame, or None."""

    with state_lock:
        if latest_frame is None:
            return None

        return latest_frame.copy()


def is_camera_ready():
    """True once a camera frame has been read and the camera is up."""

    with state_lock:
        return latest_frame is not None


def clear_vision_state():
    """Drop face results and the last frame (camera is down)."""

    global face_count
    global face_results
    global latest_frame

    with state_lock:
        face_count = 0
        face_results = []
        latest_frame = None

    ui.set_status("camera", "not available")


def _camera_candidates():
    """
    Devices to try, in order: CAMERA_DEVICE, any other by-id webcam
    capture node (camera swapped), then CAMERA_FALLBACK_INDEXES.
    Each is (what to pass to VideoCapture, label, /dev/videoN).
    """

    candidates = []

    by_id = [CAMERA_DEVICE] if CAMERA_DEVICE else []
    by_id += sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))

    for path in by_id:
        if os.path.exists(path):
            candidates.append((path, path, os.path.realpath(path)))

    # Metadata nodes (by-id "-index1" and up) can't capture; skip
    # them when trying plain indexes.
    metadata_nodes = {
        os.path.realpath(path)
        for path in glob.glob("/dev/v4l/by-id/*-video-index*")
        if not path.endswith("-video-index0")
    }

    for index in CAMERA_FALLBACK_INDEXES:
        node = f"/dev/video{index}"
        if os.path.exists(node) and node not in metadata_nodes:
            candidates.append((index, f"index {index}", node))

    # Try each /dev/videoN only once.
    seen = set()
    unique = []

    for candidate in candidates:
        if candidate[2] not in seen:
            seen.add(candidate[2])
            unique.append(candidate)

    return unique


def open_camera():
    """
    Open the first camera that works and return the VideoCapture,
    or None. A camera only counts if it opens and a test frame can
    be read.
    """

    for source, label, node in _camera_candidates():

        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)

        try:
            if cap.isOpened():

                cap.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"MJPG")
                )
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ret, frame = cap.read()

                if ret and frame is not None:
                    print(f"\n[{NAME}] Camera opened: {label} ({node})")
                    return cap

        except cv2.error as error:
            print(f"\n[{NAME}] Camera {label} failed: {error}")

        cap.release()

    return None


def wait_for_camera():
    """
    Retry open_camera() every CAMERA_RECONNECT_DELAY seconds until
    it works (returns the capture) or shutdown is requested
    (returns None).
    """

    while not camera_stop_event.is_set():

        cap = open_camera()

        if cap is not None:
            return cap

        camera_stop_event.wait(CAMERA_RECONNECT_DELAY)

    return None


def start_face_detection():
    """
    Camera thread. Runs until stop_face_detection(); an unexpected error
    restarts the camera instead of ending the thread.
    """

    detector, recognizer = create_models()

    load_faces()

    # Don't clear camera_stop_event here: a stop requested while
    # the models were loading must not be lost.

    while not camera_stop_event.is_set():

        run_camera(detector, recognizer)

        camera_stop_event.wait(CAMERA_RECONNECT_DELAY)


def run_camera(detector, recognizer):
    """Open the camera and process its frames."""

    global face_count
    global face_results
    global latest_frame

    cap = open_camera()

    if cap is None:
        print(
            f"[{NAME}] Error: Could not open camera. Retrying every "
            f"{CAMERA_RECONNECT_DELAY:g}s..."
        )

        cap = wait_for_camera()

        if cap is None:
            # Shutdown was requested while waiting.
            print(f"[{NAME}] Vision system stopped.")
            return

    print(f"\n========== {NAME} VISION ==========")
    print("Headless mode enabled. No GUI will be created.")
    print("Multiple-face recognition enabled.")
    print("Voice registration is enabled.")
    print("===================================\n")

    interval = 1.0 / max(FACE_DETECTION_FPS, 0.1)
    stream_interval = 1.0 / max(STREAM_FPS, 0.1)

    # When the next face detection is due. Only used while someone
    # watches the live view and frames are read faster than this.
    next_detection = 0.0

    # Consecutive failed reads; the warning is printed once per
    # outage, on the first one.
    read_failures = 0

    try:
        while not camera_stop_event.is_set():

            # A viewer of the live view keeps frames coming while
            # JARVIS speaks; detection stays paused.
            viewing = has_viewers()
            paused = vision_pause_event.is_set()

            if paused and not viewing:
                camera_stop_event.wait(0.05)
                continue

            loop_started = time.monotonic()

            ret, frame = cap.read()

            # Stop promptly if shutdown was requested during capture.
            if camera_stop_event.is_set():
                break

            if not ret:

                read_failures += 1

                if read_failures == 1:
                    print(
                        f"\n[{NAME}] Warning: Could not read camera frame."
                    )

                stalled = (
                    time.monotonic() - loop_started > CAMERA_STALLED
                )

                if stalled or read_failures >= CAMERA_RECONNECT_FAILURES:

                    cap.release()
                    cap = None

                    print(f"\n[{NAME}] Camera lost, reconnecting...")

                    # Don't answer "who is this" / "what do you see"
                    # from old data while the camera is down.
                    clear_vision_state()

                    cap = wait_for_camera()

                    if cap is None:
                        # Shutdown was requested while waiting.
                        break

                    read_failures = 0

                    continue

                camera_stop_event.wait(0.1)
                continue

            read_failures = 0

            # Share the frame before mirroring so object detection
            # sees the real orientation. cv2.flip returns a new
            # array, so this one is never modified afterwards.
            with state_lock:
                latest_frame = frame

            publish_frame(frame)

            if viewing:

                if paused or loop_started < next_detection:

                    # This frame is only for the live view.
                    elapsed = time.monotonic() - loop_started

                    camera_stop_event.wait(
                        max(0.0, stream_interval - elapsed)
                    )
                    continue

                # Counting from the last due time keeps the average at
                # FACE_DETECTION_FPS although frames come at other
                # times.
                next_detection = interval + max(
                    next_detection, loop_started - interval
                )

            # Mirror the camera image.
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # YuNet needs the current image dimensions.
            detector.setInputSize((width, height))

            # Detect faces.
            _, faces = detector.detect(frame)

            current_results = []
            current_features = []

            # Process every face independently.
            if faces is not None:

                for face in faces:

                    try:
                        aligned_face = recognizer.alignCrop(
                            frame,
                            face
                        )

                        feature = recognizer.feature(aligned_face)

                        name, similarity = identify_face(
                            feature,
                            recognizer
                        )

                    except cv2.error as error:
                        print(
                            f"[{NAME}] Face processing error: {error}"
                        )
                        continue

                    x, y, w, h = face[:4].astype(int)

                    result = {
                        "name": name,
                        "recognized": name != "Unknown",
                        "similarity": float(similarity),
                        "bbox": (
                            int(x),
                            int(y),
                            int(w),
                            int(h)
                        )
                    }

                    current_results.append(result)
                    current_features.append(feature.copy())

            # Publish a complete snapshot of the current frame.
            with state_lock:
                face_count = len(current_results)
                face_results = current_results.copy()

            # Process registration using this frame's features.
            process_registration(current_features)

            # Shown in its own row of the terminal (see ui.py).
            known_count = sum(
                1
                for result in current_results
                if result["recognized"]
            )

            unknown_count = len(current_results) - known_count

            ui.set_status(
                "camera",
                f"Faces: {len(current_results)} | "
                f"Known: {known_count} | Unknown: {unknown_count}"
            )

            # Wait out the rest of the frame interval. wait() wakes
            # up at once if shutdown is requested.
            elapsed = time.monotonic() - loop_started

            loop_interval = (
                min(interval, stream_interval) if viewing else interval
            )

            camera_stop_event.wait(max(0.0, loop_interval - elapsed))

    except Exception as error:
        print(f"\n[{NAME}] Camera error: {error}")

    finally:
        if cap is not None:
            cap.release()

        clear_vision_state()

        if camera_stop_event.is_set():
            print(f"\n[{NAME}] Vision system stopped.")


if __name__ == "__main__":
    start_face_detection()