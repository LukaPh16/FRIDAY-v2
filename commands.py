import datetime

from camera import get_face_count, get_face_results, is_camera_ready
from config import NAME, CALLNAME
from intent import detect_intent, detect_forget, is_clear_yes
from memory import remember_fact, recall_fact
from objects import describe_scene


TIME_FORMATS = {
    "time": f"The time is %H:%M, {CALLNAME}.",
    "date": f"Today is %B %d, {CALLNAME}.",
    "day": f"Today is %A, {CALLNAME}.",
    "month": f"It is %B, {CALLNAME}.",
    "year": f"It is %Y, {CALLNAME}.",
}


def tell_time(kind):

    now = datetime.datetime.now()

    return now.strftime(TIME_FORMATS.get(kind, TIME_FORMATS["time"]))


def describe_face_count():

    if not is_camera_ready():
        return f"My camera isn't ready, {CALLNAME}."

    count = get_face_count()

    if count == 1:

        return (
            f"I currently detect one face, "
            f"{CALLNAME}."
        )

    return (
        f"I currently detect {count} faces, "
        f"{CALLNAME}."
    )


def recognize_current_people():

    if not is_camera_ready():
        return f"My camera isn't ready, {CALLNAME}."

    results = get_face_results()

    if not results:
        return (
            f"I don't currently see anyone's face, "
            f"{CALLNAME}."
        )

    total = len(results)

    known_people = [
        result["name"]
        for result in results
        if result["recognized"]
    ]

    unknown_count = sum(
        1
        for result in results
        if not result["recognized"]
    )

    parts = [
        f"I can see {total} "
        f"{'person' if total == 1 else 'people'}"
    ]

    if known_people:

        # Count how many times each name appears.
        name_counts = {}

        for name in known_people:
            name_counts[name] = name_counts.get(name, 0) + 1

        descriptions = []

        for name, count in name_counts.items():

            if count == 1:
                descriptions.append(name)
            else:
                descriptions.append(
                    f"{name}, appearing {count} times"
                )

        if len(descriptions) == 1:
            known_description = descriptions[0]
        else:
            known_description = (
                ", ".join(descriptions[:-1])
                + " and "
                + descriptions[-1]
            )

        parts.append(
            f"I recognize {known_description}"
        )

    if not known_people:
        parts.append(
            "I don't recognize anyone"
        )

    elif unknown_count == 1:
        parts.append(
            "I don't recognize one person"
        )

    elif unknown_count > 1:
        parts.append(
            f"I don't recognize {unknown_count} people"
        )

    reply = ". ".join(parts) + f", {CALLNAME}."

    return reply


# True after "forget everything" until the answer to "Are you sure?".
pending_forget_all = False


# Set when the last command was about forgetting: that exchange is
# not stored, or what was just forgotten would be in memory again.
skip_memory = False


def forget_topic(topic):

    from brain import get_brain, spoken_fact

    forgotten = get_brain().forget(topic)

    if not forgotten:
        return (
            f"I don't have anything stored about {topic}, {CALLNAME}."
        )

    print(f"[{NAME}] Forgot: " + " | ".join(forgotten))

    said = [spoken_fact(fact) for fact in forgotten]

    if len(said) == 1:
        return f"Done, {CALLNAME}. I've forgotten that {said[0]}."

    if len(said) == 2:
        return (
            f"Done, {CALLNAME}. I've forgotten that {said[0]}, "
            f"and that {said[1]}."
        )

    return (
        f"Done, {CALLNAME}. I've forgotten {len(said)} things, "
        f"including that {said[0]}."
    )


def handle_forget_confirmation(user_input):
    """
    The answer to "Are you sure, sir?". Only a clear yes deletes the
    memory. Returns a reply, or None if this was something else (then
    the memory is kept and it's handled as a normal command).
    """

    global pending_forget_all

    pending_forget_all = False

    if is_clear_yes(user_input):

        from brain import get_brain

        if get_brain().forget_everything():
            return (
                f"Done, {CALLNAME}. I've forgotten everything we talked "
                "about and everything I learned about you."
            )

        return f"I couldn't erase my memory, {CALLNAME}."

    words = user_input.split()

    if len(words) <= 4 or is_cancel_answer(user_input):
        return f"Very well, {CALLNAME}. I'll keep my memory."

    print(f"[{NAME}] Not a yes: memory kept.")

    return None


def is_cancel_answer(text):

    return bool(set(text.lower().split()) & {
        "no", "nope", "cancel", "dont", "don't", "not", "keep", "wait",
    })


def route_command(user_input):
    """
    Work out what the user means and run the matching built-in command.

    The wording doesn't have to be exact: "what's the time",
    "got the time?" and "could you tell me what time it is" all work.
    See intent.py for how this is decided.

    Returns:
        (reply, wants_face_name)

    reply is None when no built-in command matched and the
    caller should fall back to the LLM. wants_face_name is True
    when the next utterance should be used as a face name.
    """

    global pending_forget_all, skip_memory

    skip_memory = False

    if pending_forget_all:

        skip_memory = True

        reply = handle_forget_confirmation(user_input)

        if reply is not None:
            return reply, False

        skip_memory = False

    # "forget about my exam", "forget everything"
    forget, topic = detect_forget(user_input)

    if forget is not None:
        skip_memory = True

    if forget == "forget_all":

        pending_forget_all = True

        return (
            f"Are you sure, {CALLNAME}? That erases everything I remember "
            "about you and our conversations."
        ), False

    if forget == "forget":
        return forget_topic(topic), False

    # Facts first, so "remember that my car is red" and "what is
    # my wifi password" never reach the camera code or qwen.
    reply = remember_fact(user_input)

    if reply is not None:
        return reply, False

    reply = recall_fact(user_input)

    if reply is not None:
        return reply, False

    intent, time_kind = detect_intent(user_input)

    if intent == "learn_face":

        return (
            f"Of course, {CALLNAME}. "
            "What is this person's name?"
        ), True

    if intent is not None:
        print(f"[{NAME}] Understood as: {intent}")

    if intent == "time":
        return tell_time(time_kind), False

    if intent == "count":
        return describe_face_count(), False

    if intent == "who":
        return recognize_current_people(), False

    if intent == "see":
        return describe_scene(), False

    return None, False
