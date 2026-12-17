"""
Understands what the user means instead of matching exact phrases.

Each built-in intent gets a score from simple language rules:
    STRONG - clearly this intent, handled right away
    WEAK   - might be this intent, qwen is asked to decide
    0      - not this intent

A small model is too unreliable to route every sentence on its own (in
testing it sent "what is the capital of France" to the camera), so it
only breaks ties between the intents the rules already suspect. It can
never pick an intent the rules gave a score of 0.

Nothing in this file touches hardware, so it can be tested anywhere.
"""

import difflib
import re

import ollama

from config import (
    NAME,
    OLLAMA_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_THINK,
    OLLAMA_NUM_CTX,
    WAKEWORD,
    WAKEWORD_ALIASES,
    WAKEWORD_FUZZY_RATIO
)

STRONG = 2
WEAK = 1

CONTRACTIONS = {
    "what's": "what is",
    "whats": "what is",
    "who's": "who is",
    "whos": "who is",
    "where's": "where is",
    "wheres": "where is",
    "when's": "when is",
    "how's": "how is",
    "that's": "that is",
    "thats": "that is",
    "it's": "it is",
    "there's": "there is",
    "here's": "here is",
    "what're": "what are",
    "who're": "who are",
    "they're": "they are",
    "you're": "you are",
    "i'm": "i am",
    "im": "i am",
    "i've": "i have",
    "i'll": "i will",
    "you'll": "you will",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "let's": "let us",
    "today's": "today",
    "todays": "today",
}


def normalize(text):
    """Lowercase, drop punctuation and expand contractions."""

    text = text.lower().replace("’", "'").replace("`", "'")

    text = re.sub(r"[^a-z0-9' ]+", " ", text)

    words = []

    for word in text.split():
        word = CONTRACTIONS.get(word, word)
        words.append(word.replace("'", ""))

    return " ".join(" ".join(words).split())


def has_phrase(text, phrases):
    """True if any phrase appears in text as whole words."""

    padded = f" {text} "

    return any(f" {phrase} " in padded for phrase in phrases)


def has_unnegated_phrase(text, phrases):
    """Like has_phrase, but ignores "don't go to sleep" style uses."""

    padded = f" {text} "

    for phrase in phrases:

        index = padded.find(f" {phrase} ")

        if index == -1:
            continue

        before = padded[:index].split()[-2:]

        if not ({"not", "never", "dont"} & set(before)):
            return True

    return False


def index_of_any(words, targets, start=0):

    for i in range(start, len(words)):
        if words[i] in targets:
            return i

    return -1


def follows_within(words, firsts, seconds, gap):
    """True if a word from seconds comes up to gap words after one from firsts."""

    for i, word in enumerate(words):

        if word not in firsts:
            continue

        if any(w in seconds for w in words[i + 1:i + 1 + gap]):
            return True

    return False


# ---------------------------------------------------------------------------
# Wake word and mode commands (used by main.py)
# ---------------------------------------------------------------------------

WAKE_PREFIXES = {"hey", "hi", "hello", "ok", "okay", "yo", "um", "uh", "so", "oh"}


WAKE_ALIASES = {alias.lower() for alias in WAKEWORD_ALIASES} | {WAKEWORD}


def clean_word(word):
    """ "Jarvis," -> "jarvis" """

    return re.sub(r"[^a-z0-9]", "", word.lower())


def is_wakeword(word):
    """
    An alias exactly, or close enough to WAKEWORD. Fuzzy matching is
    only against WAKEWORD itself: against the aliases too, "davis"
    and "mavis" would get through.
    """

    if not word:
        return False

    if word in WAKE_ALIASES:
        return True

    ratio = difflib.SequenceMatcher(None, word, WAKEWORD).ratio()

    return ratio >= WAKEWORD_FUZZY_RATIO


def split_wakeword(text):
    """
    Find the wake word at the start of what was said, allowing up to
    two greeting words first ("hey jarvis, what time is it").

    Also accepts common mishearings (WAKEWORD_ALIASES), near misses
    ("jarvus"), and the word split in two by Whisper ("jar vis").

    Returns (found, rest_of_sentence).
    """

    words = text.split()

    for i, word in enumerate(words[:3]):

        word = clean_word(word)

        if is_wakeword(word):
            return True, " ".join(words[i + 1:])

        if word in WAKE_PREFIXES or not word:
            continue

        if i + 1 < len(words):

            joined = word + clean_word(words[i + 1])

            if is_wakeword(joined):
                return True, " ".join(words[i + 2:])

        break

    return False, text


FILLER_WORDS = {
    WAKEWORD, "ok", "okay", "well", "alright", "then", "now", "please",
    "sir", "thanks", "thank", "you", "for", "today", "and", "so", "right",
}

GOODBYE_PHRASES = {
    "goodbye", "good bye", "bye", "bye bye", "exit", "quit",
    "shut down", "shutdown", "power off", "turn off", "switch off",
    "see you", "see you later", "see ya", "later", "good night",
    "goodnight", "that is all", "that will be all", "go offline",
}


def is_goodbye(text):
    """
    Shutting down is hard to undo, so this only matches when the
    whole sentence is a goodbye, e.g. "okay bye jarvis" but not
    "turn off the lights".
    """

    words = normalize(text).split()

    while words and words[0] in FILLER_WORDS - {"you"}:
        words.pop(0)

    while words and words[-1] in FILLER_WORDS - {"see"}:
        words.pop()

    return " ".join(words) in GOODBYE_PHRASES


QUIET_PHRASES = [
    "be quiet", "quiet mode", "stop listening", "stop always listening",
    "go to sleep", "go back to sleep", "sleep mode", "shut up",
    "stop talking", "wake word mode", "only listen when i call you",
    "only when i call you", "only respond to your name", "silence",
    "take a break", "stand by", "standby",
]

ALWAYS_LISTEN_PHRASES = [
    "always listen", "always be listening", "keep listening",
    "listen all the time", "listen continuously", "listen to everything",
    "stay awake", "stay on", "do not sleep", "stop sleeping",
    "conversation mode", "always on", "no wake word", "without the wake word",
    "without your name",
]


def is_quiet_command(text):

    return has_unnegated_phrase(normalize(text), QUIET_PHRASES)


def is_always_listen_command(text):

    return has_unnegated_phrase(normalize(text), ALWAYS_LISTEN_PHRASES)


CANCEL_PHRASES = [
    "cancel", "never mind", "nevermind", "forget it", "forget about it",
    "do not save", "do not bother", "abort", "stop", "no thanks",
]


def is_cancel(text):

    return has_phrase(normalize(text), CANCEL_PHRASES)


NAME_PREFIX = re.compile(
    r"^(?:(?:okay|ok|well|so|um|uh|yes|yeah|sure)[\s,]+)*"
    r"(?:(?:his|her|their|the|my|this person's|this persons)\s+name\s+is"
    r"|(?:it|this|that|he|she)\s*(?:is|'s|s)"
    r"|(?:i\s+am|i'm|im)"
    r"|(?:call\s+(?:him|her|them|me))"
    r"|(?:name\s+is))\s+",
    re.IGNORECASE
)


def extract_person_name(raw_text):
    """
    "His name is John." -> "John"
    "This is Sarah"     -> "Sarah"
    "Mike"              -> "Mike"
    """

    name = raw_text.strip(" .,!?:;")

    name = NAME_PREFIX.sub("", name)

    name = re.sub(
        rf"[\s,]+(?:please|sir|{re.escape(WAKEWORD)}|thanks|thank you)$",
        "",
        name,
        flags=re.IGNORECASE
    )

    return name.strip(" .,!?:;")


# ---------------------------------------------------------------------------
# Built-in command intents
# ---------------------------------------------------------------------------

TIME_SUBJECTS = {
    "time": "time", "clock": "time",
    "date": "date",
    "day": "day", "weekday": "day",
    "month": "month",
    "year": "year",
}

# Words that may follow "what time" without changing the meaning,
# e.g. "what time is it right now". Anything else ("what time does
# the shop close", "what day is christmas") is not a clock question.
TIME_FOLLOWERS = {
    "is", "it", "now", "right", "today", "currently", "please", "sir",
    "exactly", "at", "the", "moment", "of", "week", "this", "we", "are",
    "in", "here", WAKEWORD, "again",
}

# "what a day", "how much time", "last year" are not clock questions.
TIME_BAD_BEFORE = {
    "a", "much", "more", "less", "some", "spare", "free", "good", "nice",
    "great", "every", "each", "one", "first", "last", "next", "whole",
}

TIME_CUES = {
    "what", "which", "tell", "know", "current", "give", "say", "check",
    "whats", "got",
}

TIME_BLOCKERS = {
    "does", "do", "did", "will", "would", "should", "until", "since",
    "zone", "long", "ago", "times", "birthday", "last", "next", "tomorrow",
    "yesterday", "after", "before", "when", "spend", "free", "busy",
}


def score_time(words):
    """Returns (score, kind) where kind is time/date/day/month/year."""

    text = " ".join(words)

    if text in ("what is today", "what is it today", "what day is it today"):
        return STRONG, "day" if "day" in words else "date"

    i = index_of_any(words, TIME_SUBJECTS)

    if i == -1:
        return 0, None

    kind = TIME_SUBJECTS[words[i]]

    if i > 0 and words[i - 1] in TIME_BAD_BEFORE:
        return 0, None

    # "what's the time in Tokyo" -> leave it to the LLM.
    if "in" in words[i + 1:] and words[-1] not in TIME_FOLLOWERS:
        return 0, None

    after = words[i + 1:]

    if any(w in TIME_BLOCKERS for w in after):
        return 0, None

    has_cue = bool(TIME_CUES & set(words[:i])) or i <= 1

    if not has_cue:
        return 0, None

    if all(w in TIME_FOLLOWERS for w in after):
        return STRONG, kind

    if len(after) <= 3:
        return WEAK, kind

    return 0, None


# "look", "watch" and "view" are left out on purpose: "do you watch
# football" is not a camera question. "what are you looking at" is
# covered by SCENE_PHRASES.
SEE_VERBS = {
    "see", "seeing", "spot", "notice", "observe", "detect", "perceive",
}

SCENE_PHRASES = [
    "in front of you", "around you", "your surroundings", "the surroundings",
    "look around", "near you", "your camera", "your view", "on camera",
    "you looking at", "the scene", "what is around", "what is here",
    "what is there", "what is nearby",
]

SEE_BLOCKERS = {
    "mean", "later", "soon", "tomorrow", "up", "forward", "like", "seem",
    "seems", "movie", "film", "show", "episode", "game", "match",
    "problem", "point", "difference", "why", "future",
}

SEE_WEAK_PHRASES = [
    "what is this", "what is that", "what are these", "what are those",
    "on the table", "on the desk", "on my desk", "in my hand",
    "anything interesting", "what am i holding", "describe the room",
    "describe this", "what is going on",
]


def score_see(words):

    text = " ".join(words)

    if SEE_BLOCKERS & set(words):
        return 0

    if has_phrase(text, SCENE_PHRASES):
        return STRONG

    if SEE_VERBS & set(words) and "you" in words:
        return STRONG

    if "describe" in words and has_phrase(
        text, ["what", "room", "area", "surroundings", "view", "scene"]
    ):
        return STRONG

    if has_phrase(text, SEE_WEAK_PHRASES):
        return WEAK

    return 0


PERSON_WORDS = {
    "person", "people", "persons", "face", "faces", "guy", "guys", "man",
    "men", "woman", "women", "girl", "boy", "kid", "kids", "human",
    "humans", "folks", "friend", "individual", "individuals",
}

DEICTIC_WORDS = {
    "this", "that", "these", "those", "he", "she", "they", "him", "her",
    "them", "there", "here", "me", "i",
}

# "who invented the telephone" is a knowledge question, not "who is
# standing in front of you".
WHO_BLOCKERS = {
    "invented", "wrote", "discovered", "founded", "created", "made", "built",
    "painted", "won", "said", "sang", "sings", "directed", "owns",
    "president", "king", "queen", "ceo", "richest", "best", "first",
    "famous", "called", "named", "played", "plays", "was", "were",
    "killed", "designed", "leads", "runs",
}

WHO_PRESENCE_PHRASES = [
    "in front of you", "you see", "you looking at", "standing", "sitting",
    "around you", "in the room", "with me", "next to me", "beside me",
    "behind me", "on camera", "at the door", "over there",
]

RECOGNIZE_VERBS = {"recognize", "recognise", "identify"}

ANYONE_WORDS = {"anyone", "anybody", "someone", "somebody"}


# "what do you know about me" asks what JARVIS remembers (the LLM
# answers from memory), not who is in front of the camera.
ABOUT_PERSON_PHRASES = [
    "about me", "about myself", "about him", "about her", "about them",
    "about us",
]


def score_who(words):

    text = " ".join(words)

    if WHO_BLOCKERS & set(words):
        return 0

    if has_phrase(text, ABOUT_PERSON_PHRASES):
        return 0

    # "remember who this is" is face registration.
    if LEARN_VERBS & set(words) and not has_phrase(text, ["do you", "did you"]):
        return 0

    if "who" in words:

        if has_phrase(text, WHO_PRESENCE_PHRASES):
            return STRONG

        i = words.index("who")

        # "who is this", "who are they", "who am i", "who is this guy".
        # Longer ones like "who is she married to" are about someone
        # mentioned in conversation, so they go to the LLM.
        if any(w in DEICTIC_WORDS for w in words[i + 1:i + 4]):

            if len(words) - i <= 4:
                return STRONG

    targets = PERSON_WORDS | DEICTIC_WORDS | ANYONE_WORDS | {"who"}

    if follows_within(words, RECOGNIZE_VERBS, targets, 4):
        return STRONG

    # "do you know who this is", "do you know me"
    know_targets = PERSON_WORDS | {
        "this", "that", "these", "those", "him", "her", "them", "me", "who",
    }

    if follows_within(words, {"know"}, know_targets, 3) and "you" in words:
        return STRONG

    # "do you remember me", "do you remember this person"
    if has_phrase(text, ["do you remember", "you remember"]) and (
        follows_within(words, {"remember"}, PERSON_WORDS | {"me", "him", "her", "them"}, 2)
    ):
        return STRONG

    # "is anyone there", "is somebody here"
    if follows_within(words, {"is", "anyone", "anybody", "someone", "somebody"},
                      {"there", "here", "around"}, 2) and (
            ANYONE_WORDS & set(words)):
        return STRONG

    return 0


PRESENCE_WORDS = {
    "here", "there", "see", "visible", "present", "front", "room", "around",
    "detect", "camera", "currently", "now", "count",
}

COUNT_BLOCKERS = {
    "live", "lived", "died", "die", "work", "world", "country", "city",
    "earth", "planet", "history", "attend", "speak", "use", "visit",
    "year", "years", "watched", "own",
}


def score_count(words):

    text = " ".join(words)

    if COUNT_BLOCKERS & set(words):
        return 0

    if has_phrase(text, ["how many"]):

        if not (PERSON_WORDS & set(words) or has_phrase(text, ["of us", "of you"])):
            return 0

        if PRESENCE_WORDS & set(words) or has_phrase(text, ["are there"]):
            return STRONG

        if len(words) <= 6:
            return WEAK

        return 0

    if follows_within(words, {"count"}, PERSON_WORDS, 2):
        return STRONG

    return 0


# "remember him", "learn my face", "scan me"
LEARN_VERBS = {
    "remember", "learn", "memorize", "memorise", "register", "scan",
    "enroll", "enrol",
}

# These only count with a face or person word: "save me a seat" and
# "add this to my list" are not face registration.
SAVE_VERBS = {"save", "store", "add", "record"}

LEARN_PRONOUNS = {"him", "her", "them", "me"}


def score_learn_face(words):

    text = " ".join(words)

    # Questions like "do you remember me" are recognition, not learning.
    if has_phrase(text, ["do you", "did you", "can you tell", "have you"]) and (
            "remember" in words or "know" in words):
        return 0

    # "remember that my car is red" is a fact, not a face.
    if "face" not in words and "faces" not in words and "who" not in words and (
            {"is", "are", "was", "were"} & set(words)):
        return 0

    any_verb = LEARN_VERBS | SAVE_VERBS

    if follows_within(words, any_verb, {"face", "faces"}, 4):
        return STRONG

    if follows_within(words, any_verb, PERSON_WORDS, 3):
        return STRONG

    if follows_within(words, LEARN_VERBS, LEARN_PRONOUNS, 2):
        return STRONG

    # "i want you to meet my friend", "meet this guy"
    if follows_within(words, {"meet"}, {"my", "this", "him", "her"}, 2):
        return STRONG

    # "remember who this is", "remember this": probably, but let qwen check.
    if follows_within(words, LEARN_VERBS, {"this", "who"}, 2):
        return WEAK

    return 0


def score_intents(text):
    """
    Score every built-in intent.

    Returns {intent: score} for intents with score > 0, and the time
    kind (time/date/day/month/year) if time scored.
    """

    words = normalize(text).split()

    if not words:
        return {}, None

    scores = {}

    time_score, time_kind = score_time(words)

    for name, score in (
        ("time", time_score),
        ("learn_face", score_learn_face(words)),
        ("count", score_count(words)),
        ("who", score_who(words)),
        ("see", score_see(words)),
    ):
        if score:
            scores[name] = score

    return scores, time_kind


# Most specific first: "how many people do you see" is a count, not a
# scene description, even though both match.
INTENT_PRIORITY = ["learn_face", "count", "who", "time", "see"]

CLASSIFIER_SYSTEM = (
    "You sort sentences spoken to a home robot that has a camera. "
    "Answer with one label only:\n"
    "time - wants the current clock time or today's date\n"
    "see - wants the robot to describe what its camera sees now\n"
    "who - wants the robot to identify a person in front of it now\n"
    "count - wants the number of people in front of the robot now\n"
    "learn_face - wants the robot to save a person's face\n"
    "chat - anything else, including questions about events, "
    "schedules, songs, facts or other people"
)

CLASSIFIER_EXAMPLES = [
    ("what time is it", "time"),
    ("what day is it today", "time"),
    ("what time is the game", "chat"),
    ("time to go", "chat"),
    ("what do you see", "see"),
    ("what is on my desk", "see"),
    ("who is this", "who"),
    ("do you recognize him", "who"),
    ("how many people are in the room", "count"),
    ("remember this face", "learn_face"),
    ("remember who this is", "learn_face"),
    ("tell me a story", "chat"),
    ("what is the biggest ocean", "chat"),
    ("who is she married to", "chat"),
    ("what day is christmas", "chat"),
    ("hi there", "chat"),
]


def ask_qwen_for_intent(text, candidates):
    """
    Let qwen pick between the suspected intents and plain chat.
    Returns an intent from candidates, or None for chat.
    """

    messages = [{"role": "system", "content": CLASSIFIER_SYSTEM}]

    for example, label in CLASSIFIER_EXAMPLES:
        messages.append({"role": "user", "content": example})
        messages.append({"role": "assistant", "content": label})

    messages.append({"role": "user", "content": text})

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "temperature": 0,
                "num_predict": 5,
                "num_ctx": OLLAMA_NUM_CTX
            },
            think=OLLAMA_THINK,
            keep_alive=OLLAMA_KEEP_ALIVE
        )

    except Exception as error:
        print(f"[{NAME}] Intent check failed: {error}")
        return None

    answer = response["message"]["content"].strip().lower()

    match = re.match(r"[a-z_]+", answer)

    label = match.group(0) if match else ""

    print(f"[{NAME}] qwen thinks {text!r} is: {label or answer!r}")

    return label if label in candidates else None


def detect_intent(text, use_llm=True):
    """
    Work out which built-in command the user means.

    Returns (intent, time_kind). intent is None when the sentence
    should go to the LLM as normal conversation.
    """

    scores, time_kind = score_intents(text)

    if not scores:
        return None, None

    strong = [name for name in INTENT_PRIORITY if scores.get(name) == STRONG]

    if strong:
        return strong[0], time_kind

    weak = [name for name in INTENT_PRIORITY if scores.get(name) == WEAK]

    if not use_llm:
        return None, None

    intent = ask_qwen_for_intent(normalize(text), weak)

    return intent, time_kind


# ---------------------------------------------------------------------------
# Fuzzy word matching (used by memory.py)
# ---------------------------------------------------------------------------

def _stem(word):

    if len(word) > 3 and word.endswith("s"):
        return word[:-1]

    return word


def words_match(a, b):
    """'color' ~ 'colour', 'keys' ~ 'key', 'favorite' ~ 'favourite'."""

    if a == b or _stem(a) == _stem(b):
        return True

    if len(a) >= 4 and len(b) >= 4:
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85

    return False


# ---------------------------------------------------------------------------
# Forgetting (used by commands.py)
# ---------------------------------------------------------------------------

FORGET_VERBS = {"forget", "erase", "delete", "remove", "wipe", "clear", "unlearn", "drop"}

# What the forgetting is about must be JARVIS's memory, not a file or
# the lights: "delete the file" is no memory command.
MEMORY_NOUNS = {
    "memory", "memories", "remember", "know", "knew", "learned", "said",
    "told", "mentioned", "say", "tell", "fact", "facts", "talked",
}

EVERYTHING_WORDS = {
    "everything", "all", "anything", "every", "whole", "entire",
    "memory", "memories",
}

# "forget everything", "wipe your memory", "delete all your memories",
# "forget everything you know about me", "erase everything I told you"
FORGET_ALL = re.compile(
    r"^(?:(?:please|can you|could you|jarvis|i want you to|now|ok|okay|just)\s+)*"
    r"(?:forget|erase|delete|wipe|clear|reset)\s+"
    r"(?:(?:all|everything|all of)\s*)?"
    r"(?:(?:of\s+)?(?:your|the)\s+)?"
    r"(?:everything|all|memory|memories|whole memory|entire memory)"
    r"(?:\s+(?:about me|you know|you know about me|you remember|i told you|"
    r"i have told you|i ever told you|we talked about|of me|please))*$"
)

# "forget about my exam", "forget what I said about Mia",
# "forget that my sister is coming"
FORGET_TOPIC = re.compile(
    r"^(?:(?:please|can you|could you|jarvis|i want you to|now|ok|okay|"
    r"just|and|also)\s+)*"
    r"(?:forget|unlearn)\s+"
    r"(?:(?:about|that|what i (?:said|told you|mentioned) about|"
    r"what i (?:said|told you)|everything about|all about|"
    r"anything about|the fact that|you know about|you heard about)\s+)*"
    r"(?P<topic>.+?)(?:\s+please)?$"
)

# "delete what I told you about my exam", "erase the memory of Mia"
FORGET_WEAK = re.compile(
    r"\b(?:erase|delete|remove|wipe|drop)\s+(?:what i (?:said|told you|"
    r"mentioned)|(?:the |your |any |all )?(?:memory|memories|facts?)|"
    r"everything)\s+(?:about|of|on)\s+(?P<topic>.+)$"
)

# "do not remember ... anymore", "stop remembering ..."
FORGET_WEAK_2 = re.compile(
    r"\b(?:do not|stop) remember(?:ing)?\s+(?:that\s+)?(?P<topic>.+?)"
    r"(?:\s+any ?more)?$"
)


def ask_qwen_yes_no(question, text):
    """qwen's yes/no to a question about text. False if unsure."""

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": question + " Answer yes or no."},
                {"role": "user", "content": text},
            ],
            options={
                "temperature": 0,
                "num_predict": 3,
                "num_ctx": OLLAMA_NUM_CTX
            },
            think=OLLAMA_THINK,
            keep_alive=OLLAMA_KEEP_ALIVE
        )
    except Exception as error:
        print(f"[{NAME}] Intent check failed: {error}")
        return False

    return response["message"]["content"].strip().lower().startswith("yes")


def detect_forget(text, use_llm=True):
    """
    Whether the user wants JARVIS to forget something.

    Returns ("forget_all", None), ("forget", topic) or (None, None).
    "forget it" and "never mind" are not memory commands, and neither
    is "don't forget ..." or "I forgot my keys".
    """

    t = normalize(text)
    words = t.split()

    if not words or not (FORGET_VERBS | {"remember", "remembering"}) & set(words):
        return None, None

    if has_phrase(t, ["do not forget", "never forget", "i forgot", "forgot"]) and \
            not has_phrase(t, ["do not remember"]):
        return None, None

    if FORGET_ALL.match(t):
        return "forget_all", None

    match = FORGET_TOPIC.match(t)

    if match:
        topic = match.group("topic").strip()

        if topic in {"it", "about it", "that", "this", "it please"}:
            return None, None

        topic_words = set(topic.split())

        if topic_words <= EVERYTHING_WORDS | {"about", "me", "you", "know", "the", "your", "of"}:
            return "forget_all", None

        return "forget", topic

    for pattern in (FORGET_WEAK, FORGET_WEAK_2):

        match = pattern.search(t)

        if match is None:
            continue

        topic = match.group("topic").strip()

        if not use_llm or ask_qwen_yes_no(
            "Is the user asking the assistant to forget something it "
            "remembers about them?", t
        ):
            return "forget", topic

    return None, None


# Answers to "Are you sure, sir?" that count as yes. Anything else
# keeps the memory.
CLEAR_YES = {
    "yes", "yeah", "yep", "yes please", "yes i am sure", "i am sure",
    "yes do it", "do it", "go ahead", "yes go ahead", "confirm",
    "confirmed", "absolutely", "yes absolutely", "affirmative", "sure",
    "yes sure", "i am", "yes i am", "definitely", "yes definitely",
    "yes forget everything", "forget everything", "yes delete it",
    "yes erase it", "yes delete everything", "yes erase everything",
}


def is_clear_yes(text):

    words = normalize(text).split()

    while words and words[0] in {"ok", "okay", "well", "um", "uh", "jarvis"}:
        words.pop(0)

    while words and words[-1] in {"sir", "jarvis", "please", "now"}:
        words.pop()

    return " ".join(words) in CLEAR_YES


# ---------------------------------------------------------------------------
# Stop words while JARVIS speaks (used by barge_in.py)
# ---------------------------------------------------------------------------

STOP_PHRASES = {
    "stop", "wait", "enough", "quiet", "never mind", "nevermind", "hold on",
    "hang on", "shush", "shh", "sh", "hush", "silence", "pause", "cancel",
    "stop it", "stop talking", "stop there", "stop that", "that is enough",
    "enough already", "okay stop", "ok stop", "no stop", "wait a second",
    "wait a minute", "one second", "one moment", "hold it", "be quiet",
    "quiet please", "shut up", "forget it", "forget about it", "skip it",
    "got it", "i got it", "that is fine", "all right stop", "alright stop",
    "stop stop", "wait wait", "no no", "no no no", "okay okay", "ok ok",
    "thanks that is enough", "thank you that is enough", "never mind that",
    "that will do", "that is all i needed",
}

STOP_WORDS = {"stop", "wait", "enough", "quiet", "shush", "hush", "shh", "silence"}

STOP_FILLERS = {
    WAKEWORD, "ok", "okay", "please", "sir", "just", "now", "alright",
    "right", "yes", "yeah", "um", "uh", "oh", "hey", "so", "thanks",
    "thank", "you", "all", "it", "there", "for", "a", "second", "moment",
    "minute", "no", "talking", "speaking", "that", "is",
}


def is_stop_request(text):
    """
    True if the words only ask JARVIS to stop talking ("stop", "wait",
    "okay, that's enough", "Jarvis, quiet please"), not a new
    question ("wait, what was the first one?").
    """

    words = [w for w in normalize(text).split() if w not in {WAKEWORD}]

    if not words:
        return False

    if " ".join(words) in STOP_PHRASES:
        return True

    # Strip polite words from both ends: "okay stop please sir".
    core = list(words)

    while core and core[0] in STOP_FILLERS - STOP_WORDS:
        core.pop(0)

    while core and core[-1] in STOP_FILLERS - STOP_WORDS:
        core.pop()

    if " ".join(core) in STOP_PHRASES:
        return True

    # Short, has a stop word, and nothing else that means something.
    return (
        len(words) <= 5
        and bool(STOP_WORDS & set(words))
        and all(w in STOP_FILLERS | STOP_WORDS for w in words)
    )
