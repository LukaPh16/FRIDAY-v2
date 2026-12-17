import datetime
import re
import time

import ollama

from config import (
    NAME,
    CALLNAME,
    OLLAMA_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_THINK,
    OLLAMA_NUM_CTX,
    LLM_MAX_TOKENS,
    LLM_MAX_SENTENCES,
)

import brain as memory_brain


def add_to_history(
    user_text, reply, source="voice", interrupted=False, person=None
):
    """
    Record an exchange, including ones answered by built-in commands.
    Stored permanently (brain.py); facts are picked out of it later in
    the background.
    """

    try:
        memory_brain.get_brain().record_turn(
            user_text, reply, source=source, interrupted=interrupted,
            person=person
        )
    except Exception as e:
        print(f"[{NAME}] Could not store the exchange: {e}")


# Short example exchanges that set JARVIS's tone. They're sent as
# real chat turns, which qwen follows far better than a transcript
# pasted into one message.
examples = [
    ("Hello", f"Hello, {CALLNAME}."),
    ("Who are you", f"I am {NAME.title()}, your personal assistant, {CALLNAME}."),
    ("are you here", f"Yes, I am here, {CALLNAME}."),
    # Shows that explanations get a few sentences.
    (
        "how does a thermostat work",
        f"A thermostat measures the room temperature with a sensor, "
        f"{CALLNAME}. When it falls below the temperature you set, it "
        "switches the heating on. Once the room is warm enough, it "
        "switches the heating off again."
    ),
]


def warmup_ollama():

    print(f"[{NAME}] Warming up Ollama...")

    ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": "hi"
            }
        ],
        options={
            "num_predict": 1,
            "num_ctx": OLLAMA_NUM_CTX
        },
        think=OLLAMA_THINK,
        keep_alive=OLLAMA_KEEP_ALIVE
    )

    print(f"[{NAME}] Ollama ready!")


def enforce_callname(text):
    """Add ", sir" once, at the end, if the text doesn't say it."""

    if CALLNAME.lower() not in text.lower():

        text = text.strip()

        if text.endswith((".", "!", "?")):

            text = text[:-1] + f", {CALLNAME}" + text[-1]

        else:

            text += f", {CALLNAME}"

    return text


def drop_callname(text):
    """'Let me know, sir.' -> 'Let me know.' (it was said already)."""

    name = re.escape(CALLNAME)

    text = re.sub(rf",\s*{name}\b(?=[.!?,]|$)", "", text, flags=re.I)

    match = re.match(rf"^{name},\s*(\w)", text, flags=re.I)

    if match:
        text = match.group(1).upper() + text[match.end():]

    return text


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

# A full stop after these is not the end of a sentence.
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g",
    "i.e", "eg", "ie", "approx", "inc", "ltd", "co", "corp", "fig", "mt",
    "vol", "dept", "a.m", "p.m", "u.s", "u.k", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "ft", "lb", "lbs", "oz", "cm", "mm", "km", "cf",
}

_END = re.compile(r"[.!?]+[\"')\]]*\s+")

_CLOSERS = ".!?\"')]"


def _ends_sentence(text, match):
    """Whether this punctuation (match of _END) ends a sentence."""

    after = text[match.end():match.end() + 1]

    # "e.g. the", "approx. five": a lowercase word follows.
    if after.islower():
        return False

    if re.search(r"[!?]", match.group(0)):
        return True

    word = re.search(r"([A-Za-z0-9.]+)$", text[:match.start()])
    word = word.group(1) if word else ""

    if word.lower().rstrip(".") in ABBREVIATIONS:
        return False

    # Initials: "J.K. Rowling", "George R. Martin" (but "So did I.")
    if word != "I" and re.fullmatch(r"(?:[A-Za-z]\.)*[A-Z]", word):
        return False

    return True


class SentenceStream:
    """
    Cuts streamed text into sentences. A sentence is only given out
    once the first letter after it has arrived, so "Mr." + " Smith",
    "3." + "5" and "J.K." + " Rowling" are never split.
    """

    def __init__(self):

        self.buffer = ""

    def feed(self, piece):

        self.buffer += piece

        sentences = []
        start = 0

        for match in _END.finditer(self.buffer):

            # Wait for the next letter before deciding.
            if match.end() >= len(self.buffer):
                break

            if _ends_sentence(self.buffer, match):
                sentence = self.buffer[start:match.end()].strip()

                if sentence:
                    sentences.append(sentence)

                start = match.end()

        self.buffer = self.buffer[start:]

        return sentences

    def flush(self):

        rest = self.buffer.strip()
        self.buffer = ""

        return rest


def split_sentences(text):

    stream = SentenceStream()

    sentences = stream.feed(text.strip() + " ")

    # feed() keeps the last sentence until more text comes.
    rest = stream.flush()

    if rest:
        sentences.append(rest)

    return sentences


def is_complete(sentence):

    return sentence.rstrip(_CLOSERS[3:]).endswith((".", "!", "?"))


def limit_sentences(text, max_sentences=LLM_MAX_SENTENCES):

    sentences = split_sentences(text)

    # num_predict can cut the last sentence off mid-word; drop it if
    # there's a complete one before it.
    if len(sentences) > 1 and not is_complete(sentences[-1]):
        sentences = sentences[:-1]

    return " ".join(sentences[:max_sentences])


_THINK = re.compile(r"<think>.*?</think>", re.S)

# Emoji and other symbols Piper would read out or choke on.
_SYMBOLS = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿️‍]"
)


def clean_spoken(text):
    """Remove markdown, list markers and emoji from a sentence."""

    text = _THINK.sub("", text)
    text = _SYMBOLS.sub("", text)
    text = re.sub(r"`+|\*+|#+|_{2,}", "", text)
    text = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", text)

    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------

# Rough token count: ~4 characters per token, plus a few tokens per
# message for the chat template.
CHARS_PER_TOKEN = 4
MESSAGE_TOKENS = 4

# Kept free besides the reply, as the estimate is rough.
SAFETY_TOKENS = 64

PROMPT_BUDGET = OLLAMA_NUM_CTX - LLM_MAX_TOKENS - SAFETY_TOKENS

# One very long typed message or old reply mustn't fill the window.
MAX_TURN_CHARS = 500
MAX_PROMPT_CHARS = 2400

SYSTEM_PROMPT = (
    "You are {name}, a personal voice assistant running on the user's own "
    "computer. Address the user as '{callname}'.\n"
    "Your replies are spoken aloud: plain sentences only, no lists, "
    "markdown, emoji or code.\n"
    "Match the length to the question. Greetings, yes or no questions "
    "and quick facts: one short sentence. When the user asks you to "
    "explain or describe something, or about past conversations and "
    "what you remember: two to four sentences. Never pad.\n"
    "When the user tells you something about their life, acknowledge it "
    "briefly and naturally, as a friend would; don't claim you already "
    "knew it.\n"
    "You remember past conversations and facts about the user, shown "
    "below. Use them naturally when they are relevant, and don't bring "
    "them up when they are not. Never invent memories: if something is "
    "not below or in the conversation, say honestly that you don't "
    "remember it.\n"
    "Follow the conversation: understand follow-ups like 'he', 'it' or "
    "'the second one'. The user may change the topic at any time."
)


def estimate_tokens(messages):

    return sum(
        len(m["content"]) / CHARS_PER_TOKEN + MESSAGE_TOKENS
        for m in messages
    )


def _clip(text, limit):

    text = (text or "").strip()

    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def _system_text(context, memories, now):

    lines = [
        SYSTEM_PROMPT.format(name=NAME.title(), callname=CALLNAME),
        f"Current date and time: {now:%A}, {now:%B} {now.day}, {now.year}, "
        f"{now:%H:%M}.",
    ]

    facts = [m for m in memories if m[1] == "fact"]
    summaries = [m for m in memories if m[1] == "summary"]
    current = [m for m in memories if m[1] == "current"]

    if facts:
        lines.append("What you know about the user (with the day you learned it):")
        lines += [f"- {m[2]}" for m in facts]

    if summaries:
        lines.append("Earlier conversations that may be relevant:")
        lines += [f"- {m[2]}" for m in summaries]

    if current:
        lines.append(current[0][2])

    turns = context.get("turns", []) if context else []
    earlier = [t for t in turns if t.get("earlier")]

    if earlier:
        last = earlier[-1]["timestamp"]
        label = memory_brain.time_label(last, now)

        if len(earlier) == len(turns):
            lines.append(
                f"The exchanges below are from your previous conversation "
                f"({label}). The user is starting a new conversation now; "
                "refer back to it only if they do."
            )
        else:
            lines.append(
                f"The first {len(earlier)} exchange(s) below are from an "
                f"earlier conversation ({label})."
            )

    return "\n".join(lines)


def _memories(context, now):
    """(score, kind, text) for every memory that could go into the prompt."""

    items = []

    if not context:
        return items

    for score, text, updated in context.get("facts", []):
        items.append((
            score, "fact",
            f"{memory_brain.day_label(updated, now)}: {text}"
        ))

    for score, text, start, end in context.get("summaries", []):
        items.append((
            score, "summary",
            f"{memory_brain.time_label(start, now)}: {text}"
        ))

    summary = context.get("summary")

    if summary:
        text, start, end, same = summary

        if same:
            line = f"Earlier in this conversation: {text}"
        else:
            line = (
                f"Your conversation before the exchanges below "
                f"({memory_brain.time_label(start, now)}): {text}"
            )

        # Kept longest: it's what the recent exchanges continue.
        items.append((2.0, "current", line))

    return items


def _turn_messages(turn):

    reply = turn["reply"] or ""

    if turn.get("interrupted"):
        reply = (reply + " [the user interrupted me here]").strip()

    return [
        {"role": "user", "content": _clip(turn["user_text"], MAX_TURN_CHARS)},
        {"role": "assistant", "content": _clip(reply, MAX_TURN_CHARS)},
    ]


def build_messages(prompt, context=None, now=None, budget=PROMPT_BUDGET):
    """
    System prompt with memories, example and recent exchanges, then
    the new message, within budget tokens. Too long: the least
    relevant memories go first, then the examples, then the oldest
    exchanges.
    """

    now = now or datetime.datetime.now()

    memories = sorted(_memories(context, now), key=lambda m: m[0], reverse=True)
    turns = [t for t in (context or {}).get("turns", []) if t.get("user_text")]
    use_examples = True
    prompt = _clip(prompt, MAX_PROMPT_CHARS)

    while True:

        messages = [{
            "role": "system",
            "content": _system_text(context, memories, now)
        }]

        if use_examples:
            for user_text, reply in examples:
                messages.append({"role": "user", "content": user_text})
                messages.append({"role": "assistant", "content": reply})

        for turn in turns:
            messages += _turn_messages(turn)

        messages.append({"role": "user", "content": prompt})

        if estimate_tokens(messages) <= budget:
            return messages

        if memories:
            memories.pop()
        elif use_examples:
            use_examples = False
        elif turns:
            turns.pop(0)
        elif len(prompt) > 200:
            prompt = _clip(prompt, len(prompt) // 2)
        else:
            return messages


# ---------------------------------------------------------------------------
# Asking qwen
# ---------------------------------------------------------------------------

def ollama_stream(messages):
    """The reply as it is generated, piece by piece."""

    stream = ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        stream=True,
        options={
            "num_predict": LLM_MAX_TOKENS,
            "temperature": 0.3,
            "num_ctx": OLLAMA_NUM_CTX
        },
        think=OLLAMA_THINK,
        keep_alive=OLLAMA_KEEP_ALIVE
    )

    try:
        for part in stream:
            yield part["message"]["content"] or ""
    finally:
        # Stops the download, and Ollama stops generating.
        stream.close()


# Timings of the last ask_ai() call.
last_stats = {}


def stream_reply(messages, on_sentence=None, should_stop=None, chat_fn=None):
    """
    Stream the reply and pass each sentence to on_sentence() as soon
    as it is complete. Stops after LLM_MAX_SENTENCES sentences or
    LLM_MAX_TOKENS tokens, or when should_stop() is true. Returns the
    reply (only the sentences given out).
    """

    chat_fn = chat_fn or ollama_stream

    started = time.perf_counter()

    splitter = SentenceStream()
    sentences = []
    tokens = 0
    first = None
    stopped = False
    limited = False
    thinking = ""

    def emit(sentence):

        nonlocal first

        sentence = clean_spoken(sentence)

        if not sentence:
            return

        # ", sir" once per reply, on the first sentence; not again in
        # later ones.
        if not sentences:
            sentence = enforce_callname(sentence)
        else:
            sentence = drop_callname(sentence)

        sentences.append(sentence)

        if first is None:
            first = time.perf_counter() - started

        if on_sentence is not None:
            on_sentence(sentence)

    stream = chat_fn(messages)

    try:
        for piece in stream:

            if should_stop is not None and should_stop():
                stopped = True
                break

            if not piece:
                continue

            tokens += 1

            # A <think> block, if the model sends one anyway.
            if thinking or piece.lstrip().startswith("<think>"):
                thinking += piece

                if "</think>" not in thinking:
                    continue

                piece = thinking.split("</think>", 1)[1]
                thinking = ""

            for sentence in splitter.feed(piece):

                emit(sentence)

                if len(sentences) >= LLM_MAX_SENTENCES:
                    limited = True
                    break

            if limited:
                break

            if tokens >= LLM_MAX_TOKENS:
                limited = True
                break

    finally:
        close = getattr(stream, "close", None)

        if close is not None:
            close()

    rest = splitter.flush()

    if rest and not stopped and len(sentences) < LLM_MAX_SENTENCES:

        # Cut off by the token limit: drop it if a complete sentence
        # came before it.
        if is_complete(rest) or not limited or not sentences:
            emit(rest)

    total = time.perf_counter() - started

    last_stats.update(
        first_sentence=first,
        total=total,
        sentences=len(sentences),
        tokens=tokens,
        stopped=stopped,
    )

    print(
        f"[{NAME}] LLM: first sentence after "
        f"{first if first is not None else total:.2f} s, done after "
        f"{total:.2f} s ({len(sentences)} sentence(s), {tokens} tokens"
        f"{', stopped' if stopped else ''})"
    )

    return " ".join(sentences)


def ask_ai(prompt, on_sentence=None, should_stop=None, chat_fn=None):
    """
    Answer prompt with qwen, using the conversation so far and what
    JARVIS remembers. Sentences go to on_sentence() while the rest is
    still being generated, so speaking can start right away. Returns
    the whole reply.
    """

    with memory_brain.user_request():

        started = time.perf_counter()

        try:
            context = memory_brain.get_brain().context_for(prompt)
        except Exception as e:
            print(f"[{NAME}] Memory lookup failed: {e}")
            context = None

        retrieval = time.perf_counter() - started

        messages = build_messages(prompt, context)

        last_stats.clear()
        last_stats["retrieval"] = retrieval
        last_stats["prompt_tokens"] = int(estimate_tokens(messages))

        reply = stream_reply(messages, on_sentence, should_stop, chat_fn)

        last_stats["retrieval"] = retrieval

        return reply
