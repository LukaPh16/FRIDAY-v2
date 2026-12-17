"""
Offline test for JARVIS's memory (brain.py) and reply streaming
(llm.py). No Ollama, microphone or speaker needed: chat and embeddings
are faked, and the database is a temporary file in /tmp, never the
real one. All names and facts below are made up.

Run: venv/bin/python test_brain.py
"""

import datetime
import json
import os
import re
import shutil
import tempfile
import threading
import time
import zlib

import numpy as np

TMP = tempfile.mkdtemp(prefix="jarvis_test_brain_", dir="/tmp")
os.environ["JARVIS_MEMORY_DB"] = os.path.join(TMP, "never_used.db")

import brain    # noqa: E402
import llm      # noqa: E402
import memory   # noqa: E402

from config import OLLAMA_NUM_CTX, LLM_MAX_TOKENS, LLM_MAX_SENTENCES, CONTEXT_TURNS  # noqa: E402

brain.IDLE_GRACE = 0.05

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def fake_embed(texts):
    """Bag of words, hashed: same words = similar."""

    vectors = []

    for text in texts:
        v = np.zeros(256, np.float32)

        for word in brain.normalize(text).split():
            v[zlib.crc32(brain.stem(word).encode()) % 256] += 1

        vectors.append(v.tolist())

    return vectors


class FakeChat:
    """
    Answers the background prompts: fact extraction from a script,
    "update" for relation checks, and a summary of the exchanges.
    """

    def __init__(self, facts_for=None, relation="update", delay=0.0):

        self.facts_for = facts_for or {}
        self.relation = relation
        self.delay = delay
        self.calls = []
        self.pieces_read = 0
        self.closed = 0

    def __call__(self, messages, fmt=None, max_tokens=200):

        system = messages[0]["content"]
        last = messages[-1]["content"]
        self.calls.append(system[:30])

        if "long-term facts" in system:
            latest = last.split("Latest message: ", 1)[1]
            answer = json.dumps({"facts": self.facts_for.get(latest, [])})
        elif "Two facts" in system:
            answer = json.dumps({"relation": self.relation})
        else:
            said = re.findall(r"\n[^:\n]+: ([^\n]+)", last)
            answer = "They talked about " + "; ".join(said[:2]) + "."

        return self._stream(answer)

    def _stream(self, answer):

        try:
            for i in range(0, len(answer), 4):
                if self.delay:
                    time.sleep(self.delay)
                self.pieces_read += 1
                yield answer[i:i + 4]
        finally:
            self.closed += 1


def new_brain(name, chat=None, embed=fake_embed, worker=True):

    path = os.path.join(TMP, name)

    return brain.Brain(
        path, chat_fn=chat or FakeChat(), embed_fn=embed,
        start_worker=worker, migrate=False
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_turns_and_restart():

    b = new_brain("turns.db")
    b.wait_idle()

    b.record_turn("hello there", "Hello, sir.", source="voice")
    b.record_turn("what's two plus two", "Four, sir.", source="text", person="Alex")
    b.record_turn("tell me about rockets", "Rockets fly", interrupted=True)
    b.close()

    b = new_brain("turns.db", worker=False)
    turns = b.recent_turns()

    check("turns survive a restart", [t["user_text"] for t in turns] ==
          ["hello there", "what's two plus two", "tell me about rockets"])
    check("source, person and interrupted are stored",
          turns[1]["source"] == "text" and turns[1]["person"] == "Alex"
          and turns[2]["interrupted"] == 1)

    for i in range(10):
        b.record_turn(f"message {i}", f"reply {i}")

    check(f"only the last {CONTEXT_TURNS} exchanges are kept word for word",
          len(b.recent_turns()) == CONTEXT_TURNS
          and b.recent_turns()[-1]["user_text"] == "message 9")
    b.close()


def test_summary_and_new_conversation():

    chat = FakeChat()
    b = new_brain("conv.db", chat)

    for i in range(CONTEXT_TURNS + 3):
        b.record_turn(f"topic number {i} please", f"About topic {i}.")

    b.wait_idle()

    rows = b.db().execute("SELECT * FROM summaries").fetchall()

    check("older turns are folded into a rolling summary",
          len(rows) == 1 and rows[0]["end_turn_id"] == 3,
          rows[0]["text"] if rows else "none")

    context = b.context_for("and the next one?")

    check("the summary is in the context, as this conversation",
          context["summary"] is not None and context["summary"][3] is True)

    b.close()

    # Five hours later: a new conversation.
    path = os.path.join(TMP, "conv.db")
    import sqlite3
    db = sqlite3.connect(path)
    db.execute("UPDATE turns SET timestamp = timestamp - 5 * 3600")
    db.commit()
    db.close()

    b = new_brain("conv.db", chat, worker=False)
    context = b.context_for("good morning")

    check("after a long gap the last turns are loaded as an earlier conversation",
          len(context["turns"]) == CONTEXT_TURNS
          and all(t["earlier"] for t in context["turns"]))

    messages = llm.build_messages("good morning", context)
    system = messages[0]["content"]

    check("the system prompt says it was an earlier conversation, with its date",
          "previous conversation" in system and "at " in system)
    check("the system prompt has the current date and time",
          datetime.datetime.now().strftime("%B") in system)

    b.close()


def test_facts_dedupe_update():

    chat = FakeChat(relation="update")
    b = new_brain("facts.db", chat, worker=False)
    b.embed_ok = True

    r1 = b.store_fact("Sam has an exam on Friday.", "plan")
    r2 = b.store_fact("Sam has an exam on Friday!", "plan")
    r3 = b.store_fact("Sam has an exam on Monday.", "plan")

    facts = b.active_facts()

    check("the same fact twice is stored once", r1 == "added" and r2 == "same")
    check("a changed fact updates the old one instead of adding one",
          r3 == "updated" and len(facts) == 1 and "Monday" in facts[0]["text"],
          facts[0]["text"])

    r4 = b.store_fact("Sam likes green tea.", "preference")
    check("an unrelated fact is added", r4 == "added" and len(b.active_facts()) == 2)

    chat.relation = "different"
    b.store_fact("Sam has an exam on Monday morning in physics.", "plan")
    check("a related but different fact is kept next to it",
          len(b.active_facts()) == 3)

    # Without an embedding model: still no duplicates.
    b2 = new_brain("facts_kw.db", FakeChat(), embed=lambda t: 1 / 0, worker=False)
    b2.embed_ok = False
    b2.store_fact("Sam plays the violin.")
    b2.store_fact("Sam plays the violin.")
    check("without embeddings duplicates are still caught",
          len(b2.active_facts()) == 1)

    b.close()
    b2.close()


def test_extraction():

    facts_for = {
        "I'm working on a project called Atlas, it's a drone.": [
            {"text": "The user is working on a drone project called Atlas.",
             "category": "project"},
            # Made up by the model: not in what the user said.
            {"text": "The user loves pizza.", "category": "preference"},
        ],
    }

    chat = FakeChat(facts_for)
    b = new_brain("extract.db", chat)
    b.wait_idle()

    b.record_turn("I'm working on a project called Atlas, it's a drone.",
                  "Sounds exciting, sir.")
    b.record_turn("What's the capital of Peru?", "Lima, sir.")
    b.wait_idle()

    texts = [f["text"] for f in b.active_facts()]

    check("facts are learned from a normal sentence, without commands",
          any("Atlas" in t for t in texts), texts)
    check("facts the user never said are thrown away",
          not any("pizza" in t for t in texts))
    check("plain questions aren't sent for extraction",
          sum("You pick out" in c for c in chat.calls) == 1)

    context = b.context_for("how is the drone project going?")
    check("the fact is found for a later question",
          context["facts"] and "Atlas" in context["facts"][0][1])

    context = b.context_for("what do you know about me")
    check("'what do you know about me' gets the facts", len(context["facts"]) >= 1)

    context = b.context_for("what is the speed of light")
    check("unrelated questions get no facts", not context["facts"])

    b.close()


def test_forget():

    b = new_brain("forget.db", worker=False)
    b.embed_ok = True

    b.record_turn("My cousin Mia is visiting on Sunday.", "Lovely, sir.")
    b.record_turn("What's the weather?", "Sunny, sir.")
    b.store_fact("The user's cousin is named Mia.", "person")
    b.store_fact("Mia is visiting the user on Sunday.", "plan")
    b.store_fact("The user is learning Spanish.", "personal")

    forgotten = b.forget("mia")
    left = [f["text"] for f in b.active_facts()]

    check("'forget about Mia' forgets the matching facts",
          len(forgotten) == 2 and left == ["The user is learning Spanish."],
          forgotten)
    check("forgotten facts are kept as inactive rows",
          b.counts()["forgotten facts"] == 2)
    check("exchanges that mentioned it are removed",
          [t["user_text"] for t in b.recent_turns()] == ["What's the weather?"])

    check("forgetting something unknown forgets nothing",
          b.forget("my dentist") == [])

    # "forget everything" asks first, and only a clear yes deletes.
    import commands

    brain.set_brain(b)

    reply, _ = commands.route_command("forget everything")
    check("'forget everything' asks for confirmation",
          "sure" in reply.lower() and b.counts()["facts"] == 1, reply)

    reply, _ = commands.route_command("no")
    check("'no' keeps the memory", b.counts()["facts"] == 1, reply)

    commands.route_command("forget everything")
    reply, _ = commands.route_command("yes I'm sure")
    counts = b.counts()
    check("a clear yes deletes everything",
          counts["facts"] == 0 and counts["turns"] == 0, reply)
    check("forget exchanges are not stored", commands.skip_memory)

    brain.set_brain(None)
    b.close()


def test_prompt_budget():

    now = time.time()

    context = {
        "facts": [
            (1.0 - i / 100, f"Fact number {i} " + "about things " * 20, now)
            for i in range(60)
        ],
        "summaries": [
            (0.5, "An old conversation " * 40, now - 86400, now - 86000)
        ],
        "summary": ("The conversation so far " * 30, now - 600, now - 300, True),
        "turns": [
            {"user_text": f"question {i} " + "word " * 30,
             "reply": "answer " * 20, "timestamp": now - 60 * (6 - i),
             "interrupted": i == 5, "earlier": False}
            for i in range(6)
        ],
    }

    messages = llm.build_messages("final question " * 200, context)
    tokens = llm.estimate_tokens(messages)
    system = messages[0]["content"]

    check("the prompt stays within the token budget",
          tokens <= OLLAMA_NUM_CTX - LLM_MAX_TOKENS,
          f"{tokens:.0f} of {OLLAMA_NUM_CTX - LLM_MAX_TOKENS}")
    check("the least relevant memories are dropped first",
          "Fact number 0 " in system and "Fact number 59 " not in system)
    check("the new message is always last",
          messages[-1]["role"] == "user" and "final question" in messages[-1]["content"])

    small = llm.build_messages("hi", {**context, "facts": context["facts"][:2],
                                      "turns": context["turns"][:2]})
    check("a small context is sent whole",
          "Fact number 1 " in small[0]["content"] and len(small) == 1 + 8 + 4 + 1)

    marked = llm.build_messages("go on", {"turns": [
        {"user_text": "explain gears", "reply": "Gears transfer force.",
         "interrupted": 1, "timestamp": now, "earlier": False}]})
    check("an interrupted reply is marked in the prompt",
          marked[-2]["content"] == "Gears transfer force. [the user interrupted me here]")


def test_sentences():

    text = (
        "Mr. Smith paid 3.5 dollars. J.K. Rowling wrote it, e.g. Harry "
        "Potter. Dr. Who is fun! Is it? Yes."
    )
    expected = [
        "Mr. Smith paid 3.5 dollars.",
        "J.K. Rowling wrote it, e.g. Harry Potter.",
        "Dr. Who is fun!",
        "Is it?",
        "Yes.",
    ]

    check("sentences split correctly", llm.split_sentences(text) == expected,
          llm.split_sentences(text))

    stream = llm.SentenceStream()
    out = []

    for ch in text:
        out += stream.feed(ch)

    out.append(stream.flush())

    check("streamed one character at a time, the same sentences",
          out == expected, out)

    stream = llm.SentenceStream()
    first = stream.feed("It costs 3.")
    second = stream.feed("5 euros. Then")

    check("'3.' + '5' is not split", first == [] and second == ["It costs 3.5 euros."],
          (first, second))

    check("limit_sentences drops a cut-off last sentence",
          llm.limit_sentences("One. Two. Three is cut") == "One. Two.")

    check("limit_sentences keeps at most LLM_MAX_SENTENCES",
          len(llm.split_sentences(llm.limit_sentences(
              "A one. B two. C three. D four. E five. F six."))) == LLM_MAX_SENTENCES)

    check("', sir' is added once, not to every sentence",
          llm.enforce_callname("Paris is big.") == "Paris is big, sir.")


def fake_llm(text, piece=3):
    def chat(messages):
        for i in range(0, len(text), piece):
            yield text[i:i + piece]
    return chat


def test_stream_limits():

    spoken = []
    reply = llm.stream_reply(
        [], spoken.append, chat_fn=fake_llm(
            "First one. Second one. Third one. Fourth one. Fifth one. Sixth.")
    )

    check(f"streaming stops after {LLM_MAX_SENTENCES} sentences",
          len(spoken) == LLM_MAX_SENTENCES and reply.endswith("Fourth one."),
          spoken)
    check("sentences are given out one by one, ', sir' on the first only",
          spoken[0] == "First one, sir." and spoken[1] == "Second one.")

    def endless(messages):
        n = 0
        while True:
            n += 1
            endless.read = n
            yield "Short one. " if n == 1 else ("Word " if n == 2 else "word ")

    spoken = []
    reply = llm.stream_reply([], spoken.append, chat_fn=endless)

    check(f"streaming stops after {LLM_MAX_TOKENS} tokens",
          endless.read == LLM_MAX_TOKENS and reply == "Short one, sir.",
          f"read {endless.read} pieces")

    spoken = []
    reply = llm.stream_reply(
        [], spoken.append,
        chat_fn=fake_llm("A complete one. And then " + "and then " * 100)
    )
    check("a sentence cut off by the token limit isn't spoken",
          spoken == ["A complete one, sir."], spoken)

    stop = threading.Event()
    spoken = []

    def on_sentence(s):
        spoken.append(s)
        stop.set()

    llm.stream_reply([], on_sentence, should_stop=stop.is_set,
                     chat_fn=fake_llm("One. Two. Three. Four."))
    check("should_stop() stops the stream (barge-in)", spoken == ["One, sir."], spoken)

    spoken = []
    llm.stream_reply([], spoken.append, chat_fn=fake_llm(
        "- **Paris** is the capital. 😀 It's nice."))
    check("markdown and emoji are removed for speech",
          spoken == ["Paris is the capital, sir.", "It's nice."], spoken)


def test_worker_abort():

    facts_for = {
        "My neighbour Leo repairs old bicycles.": [
            {"text": "The user's neighbour Leo repairs old bicycles.",
             "category": "person"},
        ],
    }

    chat = FakeChat(facts_for, delay=0.03)
    b = new_brain("abort.db", chat)
    b.wait_idle()

    b.record_turn("My neighbour Leo repairs old bicycles.", "Nice, sir.")

    # Wait until the worker is reading the extraction stream.
    deadline = time.monotonic() + 5
    while chat.pieces_read < 3 and time.monotonic() < deadline:
        time.sleep(0.01)

    read_before = chat.pieces_read

    with brain.user_request():
        time.sleep(0.3)
        read_during = chat.pieces_read
        time.sleep(0.3)
        stalled = chat.pieces_read == read_during

    check("a user request aborts the background call",
          b.stats["aborted"] >= 1 and stalled and chat.closed >= 1,
          f"read {read_before} pieces before, aborted {b.stats['aborted']}x")

    b.wait_idle(10)

    check("the aborted job is retried afterwards",
          any("Leo" in f["text"] for f in b.active_facts()))

    b.close()


def test_retrieval_and_fallbacks():

    b = new_brain("retrieve.db", worker=False)
    b.embed_ok = True

    b.store_fact("The user is building a robot dog called Rex.", "project")
    b.store_fact("The user's favourite food is ramen.", "preference")
    b.store_fact("The user's sister Zoe studies medicine.", "person")

    b.record_turn("tell me about my sister Zoe", "She studies medicine, sir.")

    started = time.perf_counter()
    context = b.context_for("what does she study again?")
    took = (time.perf_counter() - started) * 1000

    check("a follow-up finds the topic through the previous message",
          context["facts"] and "Zoe" in context["facts"][0][1],
          [f[1] for f in context["facts"]])
    check("retrieval is fast", took < 50, f"{took:.1f} ms")

    # Embeddings unavailable: keywords instead.
    b.embed_fn = lambda texts: 1 / 0
    b.embed_ok = False
    b._reload_facts()
    context = b.context_for("how is the robot dog Rex coming along")

    check("without the embedding model, keyword matching still works",
          context["facts"] and "Rex" in context["facts"][0][1])

    # A summary from yesterday is found by "yesterday".
    db = b.db()
    yesterday = time.time() - 86400
    db.execute("INSERT INTO turns (timestamp, source, user_text, reply) "
               "VALUES (?, 'voice', 'old', 'old')", (yesterday,))
    tid = db.execute("SELECT MAX(id) FROM turns").fetchone()[0]
    db.execute("INSERT INTO summaries (start_turn_id, end_turn_id, text, created) "
               "VALUES (?, ?, 'They planned a trip to the mountains.', ?)",
               (tid, tid, yesterday))
    db.execute("INSERT INTO summaries (start_turn_id, end_turn_id, text, created) "
               "VALUES (?, ?, 'Newest summary.', ?)", (tid + 1, tid + 1, time.time()))
    db.commit()
    b._reload_summaries()

    context = b.context_for("what did we talk about yesterday")
    check("'yesterday' finds yesterday's conversation",
          any("mountains" in s[1] for s in context["summaries"]))

    b.close()


def test_migration_and_recall():

    original_load = memory.load_memory
    memory.load_memory = lambda: {"my favorite color": "teal"}

    try:
        b = new_brain("migrate.db", worker=True)
        b.migrate_memory_json()
        b.wait_idle()

        texts = [f["text"] for f in b.active_facts()]
        check("memory.json facts are copied once, as sentences",
              texts == ["The user's favorite color is teal."], texts)

        b.migrate_memory_json()
        b.wait_idle()
        check("migration runs only once", len(b.active_facts()) == 1)
        b.close()

        memory.load_memory = lambda: {}
        check("recall_fact lets memory questions through to the LLM",
              memory.recall_fact("do you remember the project I mentioned") is None
              and memory.recall_fact("what was my project called again") is None)

    finally:
        memory.load_memory = original_load


def test_ask_ai():

    b = new_brain("ask.db", worker=False)
    b.embed_ok = True
    b.store_fact("The user is building a robot dog called Rex.", "project")
    brain.set_brain(b)

    seen = {}

    def chat(messages):
        seen["messages"] = messages
        yield from fake_llm("It is going well. Rex can walk now.")(messages)

    spoken = []
    reply = llm.ask_ai("how is the robot dog going", spoken.append, chat_fn=chat)

    check("ask_ai streams sentences and returns the whole reply",
          spoken == ["It is going well, sir.", "Rex can walk now."]
          and reply == "It is going well, sir. Rex can walk now.")
    check("ask_ai puts the remembered fact into the prompt",
          "Rex" in seen["messages"][0]["content"])
    check("ask_ai marks a user request while it runs",
          not brain.USER_REQUEST.is_set())

    brain.set_brain(None)
    b.close()


def main():

    try:
        for test in (
            test_turns_and_restart,
            test_summary_and_new_conversation,
            test_facts_dedupe_update,
            test_extraction,
            test_forget,
            test_prompt_budget,
            test_sentences,
            test_stream_limits,
            test_worker_abort,
            test_retrieval_and_fallbacks,
            test_migration_and_recall,
            test_ask_ai,
        ):
            print(f"\n-- {test.__name__}")
            test()

    finally:
        shutil.rmtree(TMP, ignore_errors=True)

    print(f"\n{sum(results)}/{len(results)} checks passed")

    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
