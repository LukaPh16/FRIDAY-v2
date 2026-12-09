import cv2
import json
import os
import threading
import numpy as np
import time

from config import NAME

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

CAMERA_INDEX = 0

FRAME_WIDTH = 640

# Cap face detection so it doesn't hog the CPU that the voice (TTS) also
# needs. Uncapped, it runs at full camera speed and speech stutters
# (ALSA underruns).
FACE_DETECTION_FPS = 10
FRAME_HEIGHT = 480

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


def start_face_detection():
    global face_count
    global face_results
    global latest_frame

    detector, recognizer = create_models()

    load_faces()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"[{NAME}] Error: Could not open camera.")
        cap.release()
        return

    print(f"\n========== {NAME} VISION ==========")
    print("Headless mode enabled. No GUI will be created.")
    print("Multiple-face recognition enabled.")
    print("Voice registration is enabled.")
    print("===================================\n")

    # Don't clear camera_stop_event here: a stop requested while
    # the models were loading must not be lost.

    interval = 1.0 / max(FACE_DETECTION_FPS, 0.1)

    try:
        while not camera_stop_event.is_set():

            if vision_pause_event.is_set():
                camera_stop_event.wait(0.05)
                continue

            loop_started = time.monotonic()

            ret, frame = cap.read()

            # Stop promptly if shutdown was requested during capture.
            if camera_stop_event.is_set():
                break

            if not ret:
                print(
                    f"\n[{NAME}] Warning: Could not read camera frame."
                )
                time.sleep(0.1)
                continue

            # Share the frame before mirroring so object detection
            # sees the real orientation. cv2.flip returns a new
            # array, so this one is never modified afterwards.
            with state_lock:
                latest_frame = frame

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

            # Print status only when face information changes.
            known_count = sum(
                1
                for result in current_results
                if result["recognized"]
            )

            unknown_count = len(current_results) - known_count

            print(
                f"\r[{NAME} Vision] Faces: {len(current_results)} | "
                f"Known: {known_count} | Unknown: {unknown_count}",
                end="",
                flush=True
            )

            # Wait out the rest of the frame interval. wait() wakes
            # up at once if shutdown is requested.
            elapsed = time.monotonic() - loop_started

            camera_stop_event.wait(max(0.0, interval - elapsed))

    except Exception as error:
        print(f"\n[{NAME}] Camera error: {error}")

    finally:
        camera_stop_event.set()

        cap.release()

        with state_lock:
            face_count = 0
            face_results = []
            latest_frame = None

        print(f"\n[{NAME}] Vision system stopped.")

if __name__ == "__main__":
    start_face_detection()