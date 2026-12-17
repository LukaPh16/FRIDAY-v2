"""
JARVIS's long-term memory: every exchange, facts about the user and
conversation summaries, kept in one SQLite file (config.MEMORY_DB) so
they survive restarts.

    turns      every exchange, voice or typed, LLM or built-in command
    facts      short sentences about the user, learned without commands
    summaries  a few sentences per conversation, for older context

Everything slow (fact extraction, embeddings of new facts, summaries)
runs in one background thread after the reply has been spoken. A user
request always wins: user_request() aborts the background Ollama call,
and the job is retried once JARVIS is idle again.

Nothing here crashes JARVIS: if the database or Ollama fails, it is
logged once and JARVIS goes on without that part of its memory.

    python3 brain.py --stats    counts and the newest facts
    python3 brain.py --reset    delete all of JARVIS's memory
"""

import datetime
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time

from collections import deque
from contextlib import contextmanager

import numpy as np

from config import (
    NAME,
    CALLNAME,
    OWNER_NAME,
    MEMORY_DB,
    MEMORY_FILE,
    CONTEXT_TURNS,
    NEW_CONVERSATION_AFTER,
    EMBED_MODEL,
    FACTS_TOP_K,
    SUMMARIES_TOP_K,
    FACT_MIN_SIMILARITY,
    SUMMARY_MIN_SIMILARITY,
    FACT_SAME_SIMILARITY,
    FACT_RELATED_SIMILARITY,
    FORGET_SIMILARITY,
    MEMORY_DEBUG,
    OLLAMA_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_THINK,
    OLLAMA_NUM_CTX,
)
from intent import normalize

CATEGORIES = ["project", "person", "preference", "plan", "personal", "other"]

# Seconds JARVIS must be idle before background work starts, so a
# quick follow-up question doesn't have to wait for Ollama.
IDLE_GRACE = 1.0

# Exchanges folded into a summary per background call.
SUMMARY_BATCH = 8

# Longest summary kept (characters).
SUMMARY_MAX_CHARS = 700


def log(message):

    print(f"[{NAME}] Memory: {message}")


# ---------------------------------------------------------------------------
# "A user request is in progress"
# ---------------------------------------------------------------------------

USER_REQUEST = threading.Event()

_user_lock = threading.Lock()
_user_depth = 0
_main_busy = False
_last_request_end = 0.0
_abort_hooks = []


def _enter_request():

    global _user_depth

    with _user_lock:
        _user_depth += 1
        USER_REQUEST.set()

    # Make Ollama free for the user right away.
    for hook in list(_abort_hooks):
        try:
            hook()
        except Exception:
            pass


def _leave_request():

    global _user_depth, _last_request_end

    with _user_lock:
        _user_depth = max(0, _user_depth - 1)

        if _user_depth == 0:
            _last_request_end = time.monotonic()
            USER_REQUEST.clear()


@contextmanager
def user_request():
    """Background work pauses while this is active."""

    _enter_request()

    try:
        yield
    finally:
        _leave_request()


def set_user_busy(busy):
    """
    The main loop's own flag: True from the moment the user starts
    talking or typing until the reply has been spoken. Calling it
    twice with the same value does nothing.
    """

    global _main_busy

    if busy and not _main_busy:
        _main_busy = True
        _enter_request()

    elif not busy and _main_busy:
        _main_busy = False
        _leave_request()


def idle_for():

    if USER_REQUEST.is_set():
        return 0.0

    return time.monotonic() - _last_request_end


class Aborted(Exception):
    """A background Ollama call was stopped for a user request."""


# ---------------------------------------------------------------------------
# Ollama (replaced by fakes in the tests)
# ---------------------------------------------------------------------------

class OllamaChat:
    """
    Streaming chat for background jobs. Reading the stream can be
    stopped at any time; closing the connection makes Ollama stop
    generating. abort() does that from another thread, also while
    Ollama is still reading the prompt and hasn't sent anything yet.
    """

    def __init__(self):

        self.lock = threading.Lock()
        self.active = None

    def __call__(self, messages, fmt=None, max_tokens=200):

        import ollama

        client = ollama.Client()

        with self.lock:
            self.active = client

        try:
            stream = client.chat(
                model=OLLAMA_MODEL,
                messages=messages,
                format=fmt,
                stream=True,
                options={
                    "num_predict": max_tokens,
                    "temperature": 0,
                    "num_ctx": OLLAMA_NUM_CTX
                },
                think=OLLAMA_THINK,
                keep_alive=OLLAMA_KEEP_ALIVE
            )

            for part in stream:
                yield part["message"]["content"] or ""

        finally:
            with self.lock:
                self.active = None

            _close_client(client)

    def abort(self):

        with self.lock:
            client = self.active

        if client is not None:
            _close_client(client)


def _close_client(client):

    try:
        client._client.close()
    except Exception:
        pass


def ollama_embed(texts):

    import ollama

    response = ollama.embed(
        model=EMBED_MODEL,
        input=list(texts),
        keep_alive=OLLAMA_KEEP_ALIVE
    )

    return response["embeddings"]


def ollama_pull_embedder():

    import ollama

    ollama.pull(EMBED_MODEL)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

STOPWORDS = {
    "the", "a", "an", "of", "is", "are", "was", "were", "to", "for", "in",
    "on", "at", "and", "or", "but", "what", "where", "who", "when", "which",
    "how", "why", "do", "does", "did", "you", "your", "me", "my", "i", "am",
    "it", "its", "that", "this", "these", "those", "be", "been", "has", "have",
    "had", "with", "about", "as", "by", "from", "so", "if", "not", "no", "yes",
    "can", "could", "would", "should", "will", "shall", "may", "might", "just",
    "please", "tell", "know", "remember", "say", "said", "told", "again",
    "there", "here", "we", "us", "our", "he", "she", "him", "her", "his",
    "they", "them", "their", "then", "than", "too", "very", "also", "some",
    "any", "all", "user", "users", "sir", "jarvis", "s", "let", "get", "got",
    "like", "want", "think", "thing", "things", "one", "really", "okay", "ok",
    "now", "well", "much", "many", "more", "most", "into", "out", "up",
}

# Words that say little about what to forget.
GENERIC_WORDS = STOPWORDS | {
    "forget", "forgot", "everything", "anything", "something", "stuff",
    "going", "coming", "today", "tomorrow", "yesterday", "week", "day",
    "time", "mentioned", "talked", "talk", "said", "told", "thing",
}


def stem(word):

    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]

    return word


def content_words(text, ignore=STOPWORDS):

    return [
        stem(w) for w in normalize(text).split()
        if w not in ignore and len(w) > 1
    ]


def keyword_score(query_words, text):
    """Share of query_words (stemmed) found in text, 0-1."""

    if not query_words:
        return 0.0

    words = set(content_words(text, ignore=set()))

    return sum(1 for w in query_words if w in words) / len(query_words)


def to_blob(vector):

    return np.asarray(vector, dtype=np.float32).tobytes()


def from_blob(blob):

    return np.frombuffer(blob, dtype=np.float32)


def unit_rows(matrix):

    matrix = np.asarray(matrix, dtype=np.float32)

    if matrix.ndim == 1:
        matrix = matrix[None, :]

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0

    return matrix / norms


def day_label(timestamp, now=None):
    """'today', 'yesterday' or 'Dec 12', for the prompt."""

    when = datetime.datetime.fromtimestamp(timestamp)
    now = now or datetime.datetime.now()

    days = (now.date() - when.date()).days

    if days == 0:
        return "today"

    if days == 1:
        return "yesterday"

    if days < 7:
        return f"{when:%A}, {when:%b} {when.day}"

    return f"{when:%b} {when.day}" + (
        "" if when.year == now.year else f", {when.year}"
    )


def time_label(timestamp, now=None):

    when = datetime.datetime.fromtimestamp(timestamp)

    return f"{day_label(timestamp, now)} at {when:%H:%M}"


WEEKDAYS = [
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday",
]

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "a": 1, "an": 1, "couple": 2, "few": 3,
}


def date_range(text, now=None):
    """
    The time span a question is about, as (start, end) timestamps, or
    None. "yesterday", "this morning", "last week", "on Monday",
    "three days ago", ...
    """

    now = now or datetime.datetime.now()
    t = normalize(text)
    midnight = datetime.datetime.combine(now.date(), datetime.time())

    def day(offset):
        start = midnight - datetime.timedelta(days=offset)
        return start.timestamp(), (start + datetime.timedelta(days=1)).timestamp()

    if re.search(r"\bday before yesterday\b", t):
        return day(2)

    if re.search(r"\b(yesterday|last night)\b", t):
        return day(1)

    if re.search(r"\b(today|this morning|this afternoon|this evening|tonight|earlier)\b", t):
        return midnight.timestamp(), now.timestamp()

    match = re.search(r"\b(\d+|" + "|".join(NUMBER_WORDS) + r") days? ago\b", t)

    if match:
        value = match.group(1)
        n = int(value) if value.isdigit() else NUMBER_WORDS[value]
        return day(n)

    if re.search(r"\blast week\b", t):
        return (midnight - datetime.timedelta(days=7)).timestamp(), midnight.timestamp()

    if re.search(r"\bthis week\b", t):
        start = midnight - datetime.timedelta(days=now.weekday())
        return start.timestamp(), now.timestamp()

    if re.search(r"\blast month\b", t):
        return (midnight - datetime.timedelta(days=31)).timestamp(), midnight.timestamp()

    match = re.search(r"\b(?:on|last) (" + "|".join(WEEKDAYS) + r")\b", t)

    if match:
        back = (now.weekday() - WEEKDAYS.index(match.group(1))) % 7 or 7
        return day(back)

    return None


# Questions about everything JARVIS knows, which no single fact is
# similar to.
BROAD_RECALL = re.compile(
    r"\b(know about me|remember about me|what do you know|"
    r"what do you remember|about myself|tell me about me|"
    r"what have i told you|what did i tell you|everything you know|"
    r"what you know about me|what you remember)\b"
)


def calendar_line(now=None):
    """Today and the next six days, so qwen can turn "on Friday" into a date."""

    now = now or datetime.datetime.now()

    days = [
        f"{d:%A} {d:%B} {d.day}"
        for d in (now + datetime.timedelta(days=i) for i in range(1, 7))
    ]

    return (
        f"Today is {now:%A}, {now:%B} {now.day}, {now.year}. "
        f"Coming days: {', '.join(days)}."
    )


# ---------------------------------------------------------------------------
# Prompts for the background jobs
# ---------------------------------------------------------------------------

FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES}
                },
                "required": ["text", "category"]
            }
        }
    },
    "required": ["facts"]
}

RELATION_SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": ["same", "update", "different"]}
    },
    "required": ["relation"]
}

EXTRACT_SYSTEM = (
    "You pick out long-term facts about {subject} from what {subject} just "
    "said to a voice assistant. Answer with JSON: "
    '{{"facts": [{{"text": ..., "category": ...}}]}}.\n'
    "Rules:\n"
    "- Only use the LATEST message. The earlier exchange is only there so "
    "you understand words like 'he' or 'it'.\n"
    "- Only durable facts about {subject}: their life, work, projects, "
    "plans and appointments, preferences, and people they know.\n"
    "- Each fact is one short sentence that makes sense on its own and "
    "starts with '{subject}' or a person's name. No pronouns.\n"
    "- For plans, write the real date using the calendar below.\n"
    "- Return an empty list for greetings, small talk, questions, "
    "requests, commands, and anything temporary (what {subject} is doing "
    "or feeling right now).\n"
    "- Never use anything the assistant said. Never guess.\n"
    "Categories: project, person, preference, plan, personal, other.\n"
    "{calendar}"
)

# Made-up people and things; nothing about the real user.
EXTRACT_EXAMPLES = [
    (
        "Latest message: My brother Tom just moved to Berlin.",
        {"facts": [{"text": "{subject}'s brother is named Tom and lives in Berlin.",
                    "category": "person"}]}
    ),
    (
        "Latest message: what's the weather like",
        {"facts": []}
    ),
    (
        "Latest message: I'm writing a game called Skyfall in Rust, and I "
        "hate coffee.",
        {"facts": [
            {"text": "{subject} is writing a game called Skyfall in Rust.",
             "category": "project"},
            {"text": "{subject} hates coffee.", "category": "preference"}
        ]}
    ),
    (
        "Latest message: I'm so tired right now",
        {"facts": []}
    ),
]

RELATION_SYSTEM = (
    "Two facts about a person. Answer with JSON {\"relation\": ...}:\n"
    "same - they say the same thing\n"
    "update - the new fact changes, corrects or replaces the old one\n"
    "different - they are about different things, keep both"
)

SUMMARY_SYSTEM = (
    "You keep a short running summary of a conversation between {subject} "
    "and their voice assistant {name}. Write the updated summary in at most "
    "four short sentences: the topics, what {subject} said, asked or "
    "decided, and anything left open. Refer to the user as {subject}. "
    "Plain sentences only, no lists."
)


# ---------------------------------------------------------------------------
# The brain
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    source TEXT,
    user_text TEXT,
    reply TEXT,
    interrupted INTEGER NOT NULL DEFAULT 0,
    person TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    category TEXT,
    created REAL,
    updated REAL,
    source_turn_id INTEGER,
    embedding BLOB,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_turn_id INTEGER,
    end_turn_id INTEGER,
    text TEXT,
    created REAL,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


class Brain:

    def __init__(
        self,
        path=MEMORY_DB,
        chat_fn=None,
        embed_fn=None,
        pull_fn=None,
        start_worker=True,
        migrate=True
    ):
        self.path = path

        if chat_fn is None:
            chat_fn = OllamaChat()
            _abort_hooks.append(chat_fn.abort)

        self.chat_fn = chat_fn
        self.embed_fn = embed_fn if embed_fn is not None else ollama_embed
        self.pull_fn = pull_fn if pull_fn is not None else (
            ollama_pull_embedder if embed_fn is None else None
        )

        self.local = threading.local()
        self.connections = []
        self.conn_lock = threading.Lock()

        # Problems already printed, so each is only printed once.
        self.reported = set()

        self.ok = True

        # In-memory copies for fast retrieval.
        self.cache_lock = threading.RLock()
        self.recent = deque(maxlen=CONTEXT_TURNS)
        self.facts = []          # dicts: id, text, category, created, updated
        self.fact_matrix = None  # unit rows, same order as facts (or None)
        self.summaries = []
        self.summary_matrix = None

        # None = not checked yet, False = unavailable (keywords instead).
        self.embed_ok = None

        self.jobs = deque()
        self.jobs_cond = threading.Condition()
        self.busy = False
        self.stopped = threading.Event()

        self.stats = {"aborted": 0, "jobs_done": 0}
        self.last_retrieval_ms = 0.0

        try:
            self._open()
            self._load()
        except Exception as e:
            self._fail("could not open the database", e)

        if migrate:
            self.migrate_memory_json()

        self.worker = None

        if start_worker:
            self.worker = threading.Thread(target=self._run, daemon=True)
            self.worker.start()
            self._queue(("check_embedder",))
            self._queue_backlog()

    # Database ------------------------------------------------------------

    def _open(self):

        db = self.db()

        db.executescript(SCHEMA)
        db.commit()

        # Only the owner may read it.
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def db(self):
        """This thread's connection."""

        conn = getattr(self.local, "conn", None)

        if conn is None:
            conn = sqlite3.connect(
                self.path, timeout=10, check_same_thread=False
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

            self.local.conn = conn

            with self.conn_lock:
                self.connections.append(conn)

        return conn

    def close(self):

        self.stopped.set()

        with self.jobs_cond:
            self.jobs_cond.notify_all()

        if self.worker is not None:
            self.worker.join(timeout=3)

        with self.conn_lock:
            for conn in self.connections:
                try:
                    conn.close()
                except Exception:
                    pass

            self.connections.clear()

        self.local = threading.local()

    def _fail(self, what, error):

        key = (what, type(error).__name__)

        if key not in self.reported:
            self.reported.add(key)
            log(f"{what}: {error}")

    def meta(self, key, default=None):

        row = self.db().execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()

        return row["value"] if row else default

    def set_meta(self, key, value):

        db = self.db()
        db.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (key, value)
        )
        db.commit()

    # Loading -------------------------------------------------------------

    def _load(self):

        db = self.db()

        rows = db.execute(
            "SELECT * FROM turns ORDER BY id DESC LIMIT ?", (CONTEXT_TURNS,)
        ).fetchall()

        with self.cache_lock:
            self.recent.clear()

            for row in reversed(rows):
                self.recent.append(dict(row))

        self._reload_facts()
        self._reload_summaries()

    def _reload_facts(self):

        rows = self.db().execute(
            "SELECT id, text, category, created, updated, embedding "
            "FROM facts WHERE active = 1 ORDER BY id"
        ).fetchall()

        facts = [dict(row) for row in rows]

        matrix = self._matrix(facts)

        for fact in facts:
            fact.pop("embedding", None)

        with self.cache_lock:
            self.facts = facts
            self.fact_matrix = matrix

    def _reload_summaries(self):

        rows = self.db().execute(
            "SELECT s.id, s.start_turn_id, s.end_turn_id, s.text, s.created, "
            "s.embedding, a.timestamp AS start_time, b.timestamp AS end_time "
            "FROM summaries s "
            "LEFT JOIN turns a ON a.id = s.start_turn_id "
            "LEFT JOIN turns b ON b.id = s.end_turn_id "
            "ORDER BY s.end_turn_id"
        ).fetchall()

        summaries = [dict(row) for row in rows]

        for s in summaries:
            s["start_time"] = s["start_time"] or s["created"]
            s["end_time"] = s["end_time"] or s["created"]

        matrix = self._matrix(summaries)

        for s in summaries:
            s.pop("embedding", None)

        with self.cache_lock:
            self.summaries = summaries
            self.summary_matrix = matrix

    @staticmethod
    def _matrix(items):
        """Unit embedding rows, or None unless every item has one."""

        if not items or any(item["embedding"] is None for item in items):
            return None

        vectors = [from_blob(item["embedding"]) for item in items]

        if len({len(v) for v in vectors}) != 1:
            return None

        return unit_rows(np.stack(vectors))

    # Embeddings ----------------------------------------------------------

    def embed(self, texts):
        """Unit vectors (one row per text), or None if not available."""

        if not self.embed_ok or not texts:
            return None

        try:
            return unit_rows(self.embed_fn(texts))
        except Exception as e:
            self._fail("embedding failed, using keywords", e)
            return None

    def _check_embedder(self):

        try:
            vectors = self.embed_fn(["hello"])
            dim = len(vectors[0])

        except Exception as e:

            missing = "not found" in str(e).lower() or "pull" in str(e).lower()

            if missing and self.pull_fn is not None:
                log(
                    f"embedding model {EMBED_MODEL} is not installed; "
                    f"downloading it now (ollama pull {EMBED_MODEL}). "
                    "Until then memories are matched by keywords."
                )

                try:
                    self.pull_fn()
                    vectors = self.embed_fn(["hello"])
                    dim = len(vectors[0])
                except Exception as e2:
                    self.embed_ok = False
                    log(
                        f"could not get {EMBED_MODEL} ({e2}). Run "
                        f"'ollama pull {EMBED_MODEL}'. Using keyword "
                        "matching for memories."
                    )
                    return
            else:
                self.embed_ok = False
                log(
                    f"embedding model {EMBED_MODEL} not available ({e}). "
                    f"Run 'ollama pull {EMBED_MODEL}'. Using keyword "
                    "matching for memories."
                )
                return

        self.embed_ok = True

        # A different model or size makes old embeddings useless.
        signature = f"{EMBED_MODEL}:{dim}"

        if self.meta("embed_model") != signature:
            db = self.db()
            db.execute("UPDATE facts SET embedding = NULL")
            db.execute("UPDATE summaries SET embedding = NULL")
            db.commit()
            self.set_meta("embed_model", signature)

        self._embed_missing()

    def _embed_missing(self):

        db = self.db()

        for table in ("facts", "summaries"):

            rows = db.execute(
                f"SELECT id, text FROM {table} WHERE embedding IS NULL"
            ).fetchall()

            for start in range(0, len(rows), 32):

                batch = rows[start:start + 32]
                vectors = self.embed([row["text"] for row in batch])

                if vectors is None:
                    return

                for row, vector in zip(batch, vectors):
                    db.execute(
                        f"UPDATE {table} SET embedding = ? WHERE id = ?",
                        (to_blob(vector), row["id"])
                    )

                db.commit()

        self._reload_facts()
        self._reload_summaries()

    # Turns ---------------------------------------------------------------

    def record_turn(
        self, user_text, reply, source="voice", interrupted=False,
        person=None
    ):
        """Store one exchange. Returns its id, or None if it failed."""

        try:
            db = self.db()

            cursor = db.execute(
                "INSERT INTO turns (timestamp, source, user_text, reply, "
                "interrupted, person) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), source, user_text or "", reply or "",
                 1 if interrupted else 0, person)
            )
            db.commit()

            turn = dict(db.execute(
                "SELECT * FROM turns WHERE id = ?", (cursor.lastrowid,)
            ).fetchone())

        except Exception as e:
            self._fail("could not store the conversation", e)
            return None

        with self.cache_lock:

            dropped = (
                self.recent[0] if len(self.recent) == self.recent.maxlen
                else None
            )

            self.recent.append(turn)

        if dropped is not None:
            self._queue(("summarize", dropped["id"]))

        if user_text and user_text.strip():
            self._queue(("extract", turn["id"]))

        return turn["id"]

    def _queue_backlog(self):
        """Work JARVIS didn't get to before it was stopped last time."""

        try:
            db = self.db()

            done = int(self.meta("extracted_upto", "0"))

            for row in db.execute(
                "SELECT id FROM turns WHERE id > ? ORDER BY id DESC LIMIT 20",
                (done,)
            ).fetchall()[::-1]:
                self._queue(("extract", row["id"]))

            with self.cache_lock:
                oldest = self.recent[0]["id"] if self.recent else None

            if oldest is not None and len(self.recent) == self.recent.maxlen:

                before = db.execute(
                    "SELECT MAX(id) FROM turns WHERE id < ?", (oldest,)
                ).fetchone()[0]

                if before is not None:
                    self._queue(("summarize", before))

        except Exception as e:
            self._fail("could not check unfinished work", e)

    def recent_turns(self):

        with self.cache_lock:
            return list(self.recent)

    def _conversation_start(self, turn_id):
        """Id of the first turn of the conversation turn_id is in."""

        rows = self.db().execute(
            "SELECT id, timestamp FROM turns WHERE id <= ? ORDER BY id DESC",
            (turn_id,)
        )

        start = turn_id
        later = None

        for row in rows:

            if later is not None and later - row["timestamp"] > NEW_CONVERSATION_AFTER:
                break

            start = row["id"]
            later = row["timestamp"]

        return start

    # Context for a reply -------------------------------------------------

    def context_for(self, message, previous=None, now=None):
        """
        Everything llm.py needs to build the prompt:

            facts      [(score, text, updated)] most relevant first
            summaries  [(score, text, start, end)] older conversations
            summary    the newest summary (just before the recent turns)
                       as (text, start, end, same_conversation) or None
            turns      the recent exchanges, oldest first, each with
                       "earlier" = True if from an earlier conversation
            last_seen  timestamp of the newest stored turn, or None
        """

        started = time.perf_counter()
        now_ts = time.time() if now is None else now.timestamp()

        turns = [dict(t) for t in self.recent_turns()]

        if previous is None and turns:
            previous = turns[-1]["user_text"]

        # Which recent turns belong to an earlier conversation.
        later = now_ts
        earlier = False

        for turn in reversed(turns):

            if later - turn["timestamp"] > NEW_CONVERSATION_AFTER:
                earlier = True

            turn["earlier"] = earlier
            later = turn["timestamp"]

        context = {
            "facts": [],
            "summaries": [],
            "summary": None,
            "turns": turns,
            "last_seen": turns[-1]["timestamp"] if turns else None,
        }

        with self.cache_lock:
            facts = list(self.facts)
            fact_matrix = self.fact_matrix
            summaries = list(self.summaries)
            summary_matrix = self.summary_matrix

        if summaries:
            newest = summaries[-1]
            first_turn = turns[0] if turns else None

            same = (
                first_turn is not None
                and not first_turn["earlier"]
                and first_turn["timestamp"] - newest["end_time"]
                <= NEW_CONVERSATION_AFTER
            )

            context["summary"] = (
                newest["text"], newest["start_time"], newest["end_time"], same
            )

            summaries = summaries[:-1]

        queries = [message] + ([previous] if previous else [])
        vectors = None

        if (fact_matrix is not None and facts) or (
            summary_matrix is not None and len(summaries)
        ):
            vectors = self.embed(queries)

        words = content_words(message)
        prev_words = content_words(previous or "")

        # The previous message helps with follow-ups ("how old is he",
        # "and the second one?"). It counts less when the new message
        # names its own topic, so changing the subject works.
        weight = 0.85 if len(words) <= 2 else 0.5

        def scores(matrix, items):

            if vectors is not None and matrix is not None and items:

                sims = matrix[:len(items)] @ vectors.T
                best = sims[:, 0]

                if sims.shape[1] > 1:
                    best = np.maximum(best, weight * sims[:, 1])

                return [float(s) for s in best], True

            return [
                max(
                    keyword_score(words, item["text"]),
                    weight * keyword_score(prev_words, item["text"])
                )
                for item in items
            ], False

        broad = bool(BROAD_RECALL.search(normalize(message)))
        span = date_range(message, now)

        # Facts
        fact_scores, embedded = scores(fact_matrix, facts)
        minimum = FACT_MIN_SIMILARITY if embedded else 0.34

        chosen = []

        for fact, score in zip(facts, fact_scores):

            in_span = span is not None and span[0] <= fact["updated"] < span[1]

            if broad or in_span or score >= minimum:
                chosen.append((score, fact))

        chosen.sort(key=lambda item: (item[0], item[1]["updated"]), reverse=True)

        context["facts"] = [
            (score, fact["text"], fact["updated"])
            for score, fact in chosen[:FACTS_TOP_K]
        ]

        # Older conversations
        summary_scores, embedded = scores(summary_matrix, summaries)
        minimum = SUMMARY_MIN_SIMILARITY if embedded else 0.34

        chosen = []

        for summary, score in zip(summaries, summary_scores):

            in_span = span is not None and (
                summary["start_time"] < span[1] and summary["end_time"] >= span[0]
            )

            if in_span:
                score = max(score, 1.0)

            if in_span or score >= minimum:
                chosen.append((score, summary))

        chosen.sort(key=lambda item: item[0], reverse=True)

        context["summaries"] = [
            (score, s["text"], s["start_time"], s["end_time"])
            for score, s in chosen[:SUMMARIES_TOP_K]
        ]

        took = (time.perf_counter() - started) * 1000
        self.last_retrieval_ms = took

        if MEMORY_DEBUG:
            log(
                f"retrieval {took:.0f} ms ({len(context['facts'])} facts, "
                f"{len(context['summaries'])} summaries, "
                f"{'embeddings' if vectors is not None else 'keywords'})"
            )

        return context

    # Facts ---------------------------------------------------------------

    def active_facts(self):

        with self.cache_lock:
            return [dict(f) for f in self.facts]

    def add_fact(self, text, category="other", source_turn_id=None):
        """Queue a fact (e.g. from "remember ..."); stored in the background."""

        self._queue(("fact", text, category, source_turn_id))

    def store_fact(self, text, category="other", source_turn_id=None):
        """
        Store a fact now, without duplicates. Returns "added", "updated",
        "same" or None. Can call qwen, so only the worker should use it.
        """

        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            return None

        if not text.endswith((".", "!", "?")):
            text += "."

        if category not in CATEGORIES:
            category = "other"

        db = self.db()
        now = time.time()

        rows = db.execute(
            "SELECT id, text, embedding FROM facts WHERE active = 1"
        ).fetchall()

        vector = self.embed([text])
        vector = vector[0] if vector is not None else None

        best = None
        best_score = 0.0

        for row in rows:

            if normalize(row["text"]) == normalize(text):
                best, best_score = row, 1.0
                break

            if vector is not None and row["embedding"] is not None:

                other = from_blob(row["embedding"])

                if len(other) != len(vector):
                    continue

                score = float(vector @ (other / (np.linalg.norm(other) or 1)))

            else:
                # Without embeddings: share of words in common.
                a = set(content_words(text))
                b = set(content_words(row["text"]))
                score = len(a & b) / max(1, len(a | b))

            if score > best_score:
                best, best_score = row, score

        same = FACT_SAME_SIMILARITY if vector is not None else 0.8
        related = FACT_RELATED_SIMILARITY if vector is not None else 0.5

        relation = "different"

        if best is not None and best_score >= same:
            relation = "same"

        elif best is not None and best_score >= related:
            relation = self._relation(best["text"], text)

        blob = to_blob(vector) if vector is not None else None

        if relation == "same":

            # Nearly identical: keep one, with the newest wording
            # ("exam on Friday" said again as "exam on Monday" must
            # not keep the old day).
            if normalize(best["text"]) != normalize(text):
                db.execute(
                    "UPDATE facts SET text = ?, category = ?, updated = ?, "
                    "source_turn_id = ?, embedding = ? WHERE id = ?",
                    (text, category, now, source_turn_id, blob, best["id"])
                )
            else:
                db.execute(
                    "UPDATE facts SET updated = ? WHERE id = ?",
                    (now, best["id"])
                )

            db.commit()
            self._reload_facts()

            return "same"

        if relation == "update":

            db.execute(
                "UPDATE facts SET text = ?, category = ?, updated = ?, "
                "source_turn_id = ?, embedding = ? WHERE id = ?",
                (text, category, now, source_turn_id, blob, best["id"])
            )
            db.commit()
            self._reload_facts()

            log(f"updated a fact: {text}")

            return "updated"

        db.execute(
            "INSERT INTO facts (text, category, created, updated, "
            "source_turn_id, embedding, active) VALUES (?, ?, ?, ?, ?, ?, 1)",
            (text, category, now, now, source_turn_id, blob)
        )
        db.commit()
        self._reload_facts()

        log(f"learned: {text}")

        return "added"

    def _relation(self, old, new):

        messages = [
            {"role": "system", "content": RELATION_SYSTEM},
            {"role": "user", "content": f"Old fact: {old}\nNew fact: {new}"},
        ]

        answer = self._bg_chat(messages, RELATION_SCHEMA, 20)

        try:
            relation = json.loads(answer)["relation"]
        except (ValueError, KeyError, TypeError):
            return "different"

        return relation if relation in ("same", "update", "different") else "different"

    # Forgetting ----------------------------------------------------------

    def find_facts(self, query):
        """Active facts that match query, most similar first."""

        words = content_words(query, ignore=GENERIC_WORDS)

        facts = self.active_facts()

        if not facts:
            return []

        with self.cache_lock:
            matrix = self.fact_matrix

        sims = None
        vector = self.embed([query]) if matrix is not None else None

        if vector is not None and matrix is not None and len(matrix) == len(facts):
            sims = (matrix @ vector[0]).tolist()

        found = []

        for i, fact in enumerate(facts):

            share = keyword_score(words, fact["text"])
            sim = sims[i] if sims is not None else 0.0

            if (
                (words and share == 1.0)
                or sim >= FORGET_SIMILARITY
                or (share >= 0.5 and sim >= 0.4)
                or (sims is None and share >= 0.5)
            ):
                found.append((max(sim, share), fact))

        found.sort(key=lambda item: item[0], reverse=True)

        return [fact for _, fact in found]

    def forget(self, query):
        """
        Forget facts about query ("my exam", "what I said about Mia"):
        they are marked inactive. Exchanges and summary sentences that
        mention it are removed too, so it doesn't come back from the
        conversation history. Returns the texts of the forgotten facts.
        """

        try:
            found = self.find_facts(query)

            db = self.db()

            for fact in found:
                db.execute(
                    "UPDATE facts SET active = 0, updated = ? WHERE id = ?",
                    (time.time(), fact["id"])
                )

            words = content_words(query, ignore=GENERIC_WORDS)

            # Words of the forgotten facts that the query names too.
            if words:
                self._scrub(words)

            db.commit()

            self._reload_facts()
            self._reload_summaries()

            return [fact["text"] for fact in found]

        except Exception as e:
            self._fail("could not forget", e)
            return []

    def _scrub(self, words):

        db = self.db()
        pattern = [re.compile(rf"\b{re.escape(w)}\w*", re.I) for w in words]

        def mentions(text):
            return text and all(p.search(text) for p in pattern)

        removed = []

        for row in db.execute(
            "SELECT id, user_text, reply FROM turns"
        ).fetchall():

            if mentions(row["user_text"]) or mentions(row["reply"]):
                removed.append(row["id"])

        if removed:
            db.executemany(
                "DELETE FROM turns WHERE id = ?", [(i,) for i in removed]
            )

            with self.cache_lock:
                kept = [t for t in self.recent if t["id"] not in removed]
                self.recent.clear()
                self.recent.extend(kept)

        for row in db.execute("SELECT id, text FROM summaries").fetchall():

            sentences = re.split(r"(?<=[.!?])\s+", row["text"] or "")
            kept = [s for s in sentences if not mentions(s)]

            if len(kept) != len(sentences):
                text = " ".join(kept).strip()

                if text:
                    db.execute(
                        "UPDATE summaries SET text = ?, embedding = NULL "
                        "WHERE id = ?", (text, row["id"])
                    )
                else:
                    db.execute("DELETE FROM summaries WHERE id = ?", (row["id"],))

        if removed:
            log(f"removed {len(removed)} exchange(s) that mentioned it")

        self._queue(("embed_missing",))

    def forget_everything(self):
        """Delete all turns, facts and summaries (memory.json is kept)."""

        try:
            with self.jobs_cond:
                self.jobs.clear()

            db = self.db()
            db.execute("DELETE FROM turns")
            db.execute("DELETE FROM facts")
            db.execute("DELETE FROM summaries")
            db.commit()

            with self.cache_lock:
                self.recent.clear()

            self._reload_facts()
            self._reload_summaries()

            log(
                "everything forgotten. memory.json (facts saved with "
                "'remember ...') and faces.json are kept."
            )

            return True

        except Exception as e:
            self._fail("could not forget everything", e)
            return False

    # memory.json ---------------------------------------------------------

    def migrate_memory_json(self):
        """Copy memory.json's facts once (memory.json stays as it is)."""

        try:
            from memory import load_memory, describe_fact

            done = set(json.loads(self.meta("migrated_keys", "[]")))

            memory = load_memory()
            new = [key for key in memory if key not in done]

            for key in new:
                self._queue((
                    "fact",
                    fact_sentence(describe_fact(key, memory[key])),
                    "other",
                    None
                ))

            if new:
                self.set_meta("migrated_keys", json.dumps(sorted(done | set(new))))
                log(f"copying {len(new)} fact(s) from {MEMORY_FILE}")

        except Exception as e:
            self._fail(f"could not read {MEMORY_FILE}", e)

    # Background worker ---------------------------------------------------

    def _queue(self, job):

        with self.jobs_cond:

            # One pending summary is enough: it covers up to the
            # newest turn that left the window.
            if job[0] == "summarize":
                self.jobs = deque(
                    j for j in self.jobs if j[0] != "summarize"
                )

            self.jobs.append(job)
            self.jobs_cond.notify()

    def wait_idle(self, timeout=30):
        """For tests: wait until every queued job is done."""

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            with self.jobs_cond:
                if not self.jobs and not self.busy:
                    return True

            time.sleep(0.02)

        return False

    def _run(self):

        while not self.stopped.is_set():

            with self.jobs_cond:

                while not self.jobs and not self.stopped.is_set():
                    self.jobs_cond.wait(timeout=1)

                if self.stopped.is_set():
                    return

            # User requests first.
            while idle_for() < IDLE_GRACE and not self.stopped.is_set():
                time.sleep(0.05)

            with self.jobs_cond:

                if not self.jobs:
                    continue

                job = self.jobs.popleft()
                self.busy = True

            try:
                self._do(job)
                self.stats["jobs_done"] += 1

            except Aborted:
                # Retried once JARVIS is idle again.
                self.stats["aborted"] += 1

                if MEMORY_DEBUG:
                    log(f"paused {job[0]} for your request")

                with self.jobs_cond:
                    self.jobs.appendleft(job)

            except Exception as e:
                self._fail(f"background {job[0]} failed", e)

            finally:
                with self.jobs_cond:
                    self.busy = False

    def _do(self, job):

        kind = job[0]

        if kind == "check_embedder":
            self._check_embedder()

        elif kind == "embed_missing":
            self._embed_missing()

        elif kind == "extract":
            self._extract(job[1])

            if job[1] > int(self.meta("extracted_upto", "0")):
                self.set_meta("extracted_upto", str(job[1]))

        elif kind == "fact":
            self.store_fact(job[1], job[2], job[3])

        elif kind == "summarize":
            self._summarize(job[1])

    def _bg_chat(self, messages, fmt=None, max_tokens=200):

        if USER_REQUEST.is_set():
            raise Aborted()

        parts = []
        stream = self.chat_fn(messages, fmt, max_tokens)

        try:
            for piece in stream:

                if USER_REQUEST.is_set():
                    raise Aborted()

                parts.append(piece)

        except Aborted:
            raise

        except Exception:
            # abort() closes the connection under us.
            if USER_REQUEST.is_set():
                raise Aborted()
            raise

        finally:
            close = getattr(stream, "close", None)

            if close is not None:
                close()

        if USER_REQUEST.is_set():
            raise Aborted()

        return "".join(parts)

    # Fact extraction -----------------------------------------------------

    def _extract(self, turn_id):

        db = self.db()

        turn = db.execute(
            "SELECT * FROM turns WHERE id = ?", (turn_id,)
        ).fetchone()

        if turn is None or not looks_informative(turn["user_text"]):
            return

        subject = subject_name(turn["person"])

        previous = db.execute(
            "SELECT user_text, reply FROM turns WHERE id < ? "
            "ORDER BY id DESC LIMIT 1", (turn_id,)
        ).fetchone()

        system = EXTRACT_SYSTEM.format(
            subject=subject,
            calendar=calendar_line(
                datetime.datetime.fromtimestamp(turn["timestamp"])
            )
        )

        messages = [{"role": "system", "content": system}]

        for example, answer in EXTRACT_EXAMPLES:
            messages.append({"role": "user", "content": example})
            messages.append({
                "role": "assistant",
                "content": json.dumps(answer).replace("{subject}", subject)
            })

        content = ""

        if previous is not None and previous["user_text"]:
            content += (
                f"Earlier exchange (context only):\n"
                f"{subject}: {previous['user_text'][:300]}\n"
                f"Assistant: {previous['reply'][:300]}\n\n"
            )

        content += f"Latest message: {turn['user_text'][:600]}"

        messages.append({"role": "user", "content": content})

        answer = self._bg_chat(messages, FACTS_SCHEMA, 200)

        try:
            facts = json.loads(answer).get("facts", [])
        except (ValueError, AttributeError):
            return

        said = set(content_words(turn["user_text"]))

        for fact in facts[:5]:

            if not isinstance(fact, dict):
                continue

            text = str(fact.get("text", "")).strip()

            if not usable_fact(text, said, subject):
                continue

            self.store_fact(text, fact.get("category", "other"), turn_id)

    # Summaries -----------------------------------------------------------

    def _summarize(self, upto_turn_id):

        db = self.db()

        start = self._conversation_start(upto_turn_id)

        row = db.execute(
            "SELECT * FROM summaries WHERE start_turn_id = ?", (start,)
        ).fetchone()

        done_until = row["end_turn_id"] if row else start - 1

        if done_until >= upto_turn_id:
            return

        turns = db.execute(
            "SELECT * FROM turns WHERE id > ? AND id <= ? ORDER BY id",
            (done_until, upto_turn_id)
        ).fetchall()

        if not turns:
            return

        # Long backlogs in pieces; the next job continues.
        turns = turns[:SUMMARY_BATCH]

        subject = subject_name(turns[-1]["person"])

        lines = []

        for t in turns:
            reply = t["reply"] + (" (interrupted)" if t["interrupted"] else "")
            lines.append(f"{subject}: {t['user_text'][:300]}")
            lines.append(f"{NAME.title()}: {reply[:300]}")

        current = row["text"] if row else "(nothing yet)"

        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM.format(
                subject=subject, name=NAME.title()
            )},
            {"role": "user", "content": (
                f"Summary so far: {current}\n\nNext exchanges:\n"
                + "\n".join(lines)
                + "\n\nUpdated summary:"
            )},
        ]

        text = self._bg_chat(messages, None, 160).strip()
        text = re.sub(r"\s+", " ", text)[:SUMMARY_MAX_CHARS]

        if not text:
            return

        vector = self.embed([text])
        blob = to_blob(vector[0]) if vector is not None else None
        end = turns[-1]["id"]

        if row:
            db.execute(
                "UPDATE summaries SET end_turn_id = ?, text = ?, created = ?, "
                "embedding = ? WHERE id = ?",
                (end, text, time.time(), blob, row["id"])
            )
        else:
            db.execute(
                "INSERT INTO summaries (start_turn_id, end_turn_id, text, "
                "created, embedding) VALUES (?, ?, ?, ?, ?)",
                (start, end, text, time.time(), blob)
            )

        db.commit()
        self._reload_summaries()

        if end < upto_turn_id:
            self._queue(("summarize", upto_turn_id))

    # Statistics ----------------------------------------------------------

    def counts(self):

        db = self.db()

        return {
            "turns": db.execute("SELECT COUNT(*) FROM turns").fetchone()[0],
            "facts": db.execute(
                "SELECT COUNT(*) FROM facts WHERE active = 1"
            ).fetchone()[0],
            "forgotten facts": db.execute(
                "SELECT COUNT(*) FROM facts WHERE active = 0"
            ).fetchone()[0],
            "summaries": db.execute("SELECT COUNT(*) FROM summaries").fetchone()[0],
        }


def subject_name(person=None):
    """Who facts are about: the recognized face, OWNER_NAME or "the user"."""

    if person:
        return person

    return OWNER_NAME or "The user"


def spoken_fact(text, person=None):
    """'The user's cousin is Mia.' -> 'your cousin is Mia', for replies."""

    text = text.rstrip(".")

    for subject in {subject_name(person), "The user", "the user"}:
        name = re.escape(subject)
        text = re.sub(rf"\b{name}'s\b", "your", text, flags=re.I)
        text = re.sub(rf"\b{name} is\b", "you are", text, flags=re.I)
        text = re.sub(rf"\b{name} was\b", "you were", text, flags=re.I)
        text = re.sub(rf"\b{name} has\b", "you have", text, flags=re.I)
        text = re.sub(rf"\b{name}\b", "you", text, flags=re.I)

    return text


def fact_sentence(described):
    """memory.describe_fact() output ("your car is red") as a fact."""

    subject = subject_name()
    possessive = f"{subject}'s"

    text = re.sub(r"\byour\b", possessive, described)
    text = re.sub(r"\byou\b", subject, text)
    text = re.sub(r"\byourself\b", subject, text)

    text = text[0].upper() + text[1:]

    return text if text.endswith(".") else text + "."


QUESTION_START = {
    "what", "where", "who", "when", "which", "how", "why", "is", "are",
    "can", "could", "would", "will", "do", "does", "did", "should", "tell",
    "explain", "describe", "give", "show", "say",
}


def looks_informative(text):
    """
    Cheap check before asking qwen: greetings, one-word replies and
    plain questions without "I"/"my" never contain facts.
    """

    words = normalize(text or "").split()

    if len(words) < 3:
        return False

    # Questions ("what was my project called?") ask about facts, they
    # don't tell new ones.
    if words[0] in QUESTION_START or (text or "").rstrip().endswith("?"):
        return False

    return True


# Facts about the conversation itself, not about the user's life.
META_FACT = re.compile(
    r"\b(?:ask(?:s|ed|ing)?|wants? to know|wanted to know|question|"
    r"inquir\w*|request\w*|is talking|talked about|"
    r"conversation)\b",
    re.I
)


def usable_fact(text, said_words, subject):
    """Throw away facts qwen made up or took from the reply."""

    if not text or len(text) > 200 or "?" in text:
        return False

    lowered = text.lower()

    if NAME.lower() in lowered or "assistant" in lowered:
        return False

    if META_FACT.search(text):
        return False

    subject_words = set(content_words(subject))
    words = [w for w in content_words(text) if w not in subject_words]

    if not words:
        return False

    # At least one real word of the fact must come from the user.
    return any(w in said_words for w in words)


# ---------------------------------------------------------------------------
# One shared brain for JARVIS
# ---------------------------------------------------------------------------

_brain = None
_brain_lock = threading.Lock()


def get_brain():

    global _brain

    with _brain_lock:

        if _brain is None:
            _brain = Brain()

        return _brain


def set_brain(brain):
    """Use another Brain (tests)."""

    global _brain

    with _brain_lock:
        _brain = brain


# ---------------------------------------------------------------------------
# python3 brain.py --stats / --reset
# ---------------------------------------------------------------------------

def _files(path):

    return [path, path + "-wal", path + "-shm"]


def _cli():

    args = sys.argv[1:]

    if not args or args[0] not in ("--stats", "--reset"):
        print("Usage: python3 brain.py --stats | --reset")
        return 2

    path = MEMORY_DB

    if not os.path.exists(path):
        print(f"No memory database at {os.path.abspath(path)}.")
        return 0

    brain = Brain(path, start_worker=False, migrate=False,
                  chat_fn=lambda *a: iter(()), embed_fn=lambda t: [])

    counts = brain.counts()

    print(f"Database: {os.path.abspath(path)}")

    for key, value in counts.items():
        print(f"  {key:16} {value}")

    if args[0] == "--stats":

        rows = brain.db().execute(
            "SELECT text, category, updated FROM facts WHERE active = 1 "
            "ORDER BY updated DESC LIMIT 15"
        ).fetchall()

        if rows:
            print("\nNewest facts:")

            for row in rows:
                print(
                    f"  {time_label(row['updated'])}  [{row['category']}] "
                    f"{row['text']}"
                )

        brain.close()
        return 0

    brain.close()

    print(
        "\nmemory.json and faces.json are NOT touched by --reset "
        "(delete them yourself if you want)."
    )

    answer = input("Type YES to delete all of JARVIS's memory: ")

    if answer.strip() != "YES":
        print("Nothing deleted.")
        return 1

    for name in _files(path):
        try:
            os.remove(name)
            print(f"Deleted {name}")
        except FileNotFoundError:
            pass

    print("JARVIS's memory is empty.")

    return 0


if __name__ == "__main__":
    sys.exit(_cli())
