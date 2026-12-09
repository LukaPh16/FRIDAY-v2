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

MIN_VOLUME = 65
SILENCE_THRESHOLD = 60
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

# Piper voice (Amy, medium quality). Files live in models/piper.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TTS_MODEL = os.path.join(
    _BASE_DIR, "models", "piper", "en_US-amy-medium.onnx"
)
TTS_CONFIG = TTS_MODEL + ".json"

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

# Object detection
OBJECT_DETECTION_FPS = 3
