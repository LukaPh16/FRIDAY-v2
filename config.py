import os

NAME = "JARVIS"
CALLNAME = "sir"

WAKEWORD = "jarvis"

# Ways Whisper commonly mishears the wake word. Any of these, as a
# whole word, counts as the wake word.
WAKEWORD_ALIASES = [
    WAKEWORD, "jarvas", "javis", "jervis", "jarvi", "travis", "jarviss",
]

# Words not in the list still count if they are this similar to
# WAKEWORD (difflib ratio, 0-1). Only checked on the first one or two
# words after an optional greeting. Higher = stricter. At 0.82,
# "jarvus"/"garvis" (0.83) wake it but "jars"/"paris"/"art is"
# (0.80/0.73) don't.
WAKEWORD_FUZZY_RATIO = 0.82

# Audio
RATE = 48000
TARGET_RATE = 16000
CHUNK_SIZE = 1024

MIN_VOLUME = 35
SILENCE_THRESHOLD = 30
SILENCE_LIMIT = 20

# Stop recording after this long even if it never goes quiet.
MAX_RECORD_SECONDS = 15

MIC_NAME = "USB Composite Device: Audio"

# Models
WHISPER_MODEL = "base"

# Passed to Whisper as initial_prompt so "Jarvis" is an expected word
# and less likely to come out as "service" or "Travis".
WHISPER_PROMPT = "Jarvis."

# With a prompt, Whisper sometimes "hears" the prompt word in silence
# or noise. A segment is thrown away when Whisper thinks it is likely
# not speech (no_speech_prob at or above this, 0-1). Lower = discards
# more.
WHISPER_NO_SPEECH_THRESHOLD = 0.6

# A segment is also thrown away when Whisper is this unsure of its
# own words (avg_logprob below this; 0 is certain, more negative is
# less sure). Set to None to turn this check off.
WHISPER_MIN_AVG_LOGPROB = -1.0

# Piper voice: Jarvis (medium quality) from Hugging Face. It is
# downloaded into models/piper/jarvis on first start if missing.
# Medium was chosen over high: on the Jetson, high took ~0.55-0.6x
# real time to synthesize vs ~0.2x for medium.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

JARVIS_VOICE_REPO = "jgkawell/jarvis"
JARVIS_VOICE_DIR = os.path.join(_BASE_DIR, "models", "piper", "jarvis")

TTS_MODEL = os.path.join(
    JARVIS_VOICE_DIR, "en", "en_GB", "jarvis", "medium",
    "jarvis-medium.onnx"
)
TTS_CONFIG = TTS_MODEL + ".json"

# Used when the Jarvis voice is missing and can't be downloaded
# (e.g. no internet).
TTS_FALLBACK_MODEL = os.path.join(
    _BASE_DIR, "models", "piper", "en_US-amy-medium.onnx"
)
TTS_FALLBACK_CONFIG = TTS_FALLBACK_MODEL + ".json"

OLLAMA_MODEL = "qwen3:1.7b"
OLLAMA_KEEP_ALIVE = "30m"

# qwen3 "thinks" before answering by default, which adds seconds of
# hidden reasoning to every reply. Off for a voice assistant.
OLLAMA_THINK = False

# Context window in tokens. JARVIS's prompts are short, and a smaller
# window uses less memory. Every ollama call must use the same value,
# or Ollama reloads the model each time it changes.
OLLAMA_NUM_CTX = 2048

# Arduino
ARDUINO_PORT = "/dev/ttyACM0"
ARDUINO_BAUD = 115200

# Memory
MEMORY_FILE = "memory.json"

# Conversation memory (brain.py): every exchange, long-term facts and
# conversation summaries in one SQLite file next to memory.json. It is
# in .gitignore and never uploaded. See README, "Memory".
# JARVIS_MEMORY_DB in the environment overrides it (tests use /tmp).
MEMORY_DB = os.environ.get("JARVIS_MEMORY_DB", "jarvis_memory.db")

# Your name, used in stored facts ("Sam is building ...") when the
# camera doesn't recognize exactly one face. Empty = "the user".
OWNER_NAME = ""

# Exchanges kept word for word in the prompt. Older ones of the
# conversation are folded into a short summary in the background.
CONTEXT_TURNS = 6

# A gap longer than this (seconds) starts a new conversation.
NEW_CONVERSATION_AFTER = 3 * 60 * 60

# Small Ollama model for embeddings (ollama pull all-minilm, ~46 MB).
# Without it, memories are matched by keywords instead.
EMBED_MODEL = "all-minilm"

# Memories added to the prompt for each message.
FACTS_TOP_K = 6
SUMMARIES_TOP_K = 2

# Minimum cosine similarity (0-1) for a memory to count as relevant.
FACT_MIN_SIMILARITY = 0.3
SUMMARY_MIN_SIMILARITY = 0.3

# A new fact at least this similar to a stored one is the same fact:
# the stored one gets the newer wording instead of a duplicate.
FACT_SAME_SIMILARITY = 0.9

# Between this and FACT_SAME_SIMILARITY qwen is asked whether the new
# fact updates the old one ("exam on Friday" -> "exam on Monday").
FACT_RELATED_SIMILARITY = 0.75

# "Forget about X" forgets facts at least this similar to X (facts
# that contain the words of X are forgotten as well).
FORGET_SIMILARITY = 0.55

# Print how long memory lookups take.
MEMORY_DEBUG = False

# Replies. Tokens and sentences are upper limits; the prompt asks for
# one short sentence for simple things and up to four when explaining
# or talking about past conversations.
LLM_MAX_TOKENS = 120
LLM_MAX_SENTENCES = 4

# Interrupting JARVIS by talking while it speaks (see README,
# "Interrupting JARVIS"). False = exactly the old behavior.
BARGE_IN_ENABLED = True

# Measure how loud JARVIS's own voice is in the mic at startup (one
# short phrase). The trigger level is that plus BARGE_IN_MARGIN_DB.
BARGE_IN_CALIBRATE = True
BARGE_IN_MARGIN_DB = 6

# Fixed trigger level in dB (same scale as MIN_VOLUME) instead of
# calibrating. None = calibrate.
BARGE_IN_DB = None

# Trigger level in dB until JARVIS's voice has been measured (only
# used when calibration is off or failed). Kept above JARVIS's own
# voice in the mic, so the first reply isn't cut off by its echo.
BARGE_IN_GUESS_DB = 71

# The mic must stay above the trigger level this long (ms).
BARGE_IN_MIN_MS = 250

# Ignored after each sentence starts playing (Bluetooth start-up burst).
BARGE_IN_IGNORE_START_MS = 200

# Seconds of speech transcribed to check it's really you, not echo.
BARGE_IN_VERIFY_SECONDS = 1.0

# If the check hears JARVIS's own words, the trigger level goes up
# this much for the rest of the reply.
BARGE_IN_FALSE_TRIGGER_RAISE_DB = 3

# Text that shares at least this share of its words with what JARVIS
# was just saying is treated as echo.
BARGE_IN_ECHO_WORD_SHARE = 0.6

# Need "Jarvis" before a command that interrupts JARVIS.
BARGE_IN_REQUIRE_WAKEWORD = False

# Optional: PulseAudio's echo canceller (module-echo-cancel) between
# the mic and the speaker. Loaded while JARVIS runs and unloaded when
# it stops; the mic is then recorded through PulseAudio instead of
# straight from ALSA. Off by default, see README.
BARGE_IN_ECHO_CANCEL = False

# Object detection
OBJECT_DETECTION_FPS = 3

# Camera
# The /dev/videoN number changes after reboots and USB reconnects, so
# the webcam is opened by its permanent by-id name (see README,
# "Camera device"). Use the "-video-index0" entry; "-index1" is the
# metadata node and can't capture.
CAMERA_DEVICE = (
    "/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_200901010001-video-index0"
)

# Tried in order if CAMERA_DEVICE (and any other by-id webcam) fails.
CAMERA_FALLBACK_INDEXES = list(range(0, 6))

# Consecutive failed frame reads before the camera is reopened.
CAMERA_RECONNECT_FAILURES = 5

# Seconds between attempts to reopen the camera.
CAMERA_RECONNECT_DELAY = 0.5

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Live camera view in the browser (see README, "Live camera view")
STREAM_ENABLED = True
STREAM_BIND = "192.168.55.1"  # USB-C cable only; "0.0.0.0" = all networks
STREAM_PORT = 8080
STREAM_PASSWORD = ""          # empty = no password
STREAM_FPS = 15               # max frames per second sent to viewers
STREAM_JPEG_QUALITY = 75
STREAM_OVERLAY = True         # default overlay on/off
STREAM_MIRROR = True          # show mirrored like a selfie view
