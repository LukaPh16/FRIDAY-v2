# JARVIS (formerly FRIDAY v2)

A voice assistant I'm building on an NVIDIA Jetson, loosely based on JARVIS from Iron Man. It was originally called FRIDAY and has been renamed to JARVIS; the repo and project folder still use the old FRIDAY-v2 name. Everything runs locally: speech recognition, the LLM, text to speech, face recognition and object detection. No cloud APIs.

Still a work in progress, so expect things to change.

## What it can do

- Listens for the wake word "Jarvis", or always listens if you tell it to
- Takes typed text too, without the wake word
- Answers questions with a small local LLM (qwen2.5:0.5b through Ollama)
- Talks back with Piper, using the Jarvis voice ([jgkawell/jarvis](https://huggingface.co/jgkawell/jarvis) on Hugging Face)
- Learns faces by voice and recognizes people later
- Describes what it sees with YOLO11n, e.g. "I see Luka, a laptop and two cups, sir."
- Remembers your conversations and what you tell it about yourself, across restarts (see [Memory](#memory))
- Can be interrupted: just start talking while it speaks (see [Interrupting JARVIS](#interrupting-jarvis))
- Tells the time and date
- Sends its current state (SLEEP, LISTEN, THINK, TALK, IDLE, OFF) to an Arduino over serial

## Hardware

- NVIDIA Jetson (JetPack, Python 3.10)
- USB microphone (recorded with `arecord` from alsa-utils)
- USB webcam
- Speaker
- Arduino on /dev/ttyACM0

## Commands

By default it only reacts after you say "Jarvis". You can say "Jarvis" (or "hey Jarvis") and wait for "Yes, sir?", or say it all at once: "Jarvis, what time is it".

You don't have to use exact wording. The examples below are just examples, and other phrasings with the same meaning work too ("got the time?", "what can you spot over there", "how many folks are here", "who's that standing there"). `intent.py` works out what you mean from the words you use. When a sentence is borderline (e.g. "what is this"), it asks qwen to decide between the likely commands and normal conversation.

| Say something like | Does |
|---|---|
| always listen / keep listening / stay awake | stops needing the wake word |
| be quiet / go to sleep / stop listening | goes back to wake word mode |
| what's the time / what's today's date / what day is it / what year is it | time and date |
| remember my favorite color is red / my keys are in the drawer, remember that | saves a fact |
| what's my favorite color / where are my keys / recall my favorite color | says the saved fact |
| forget about my exam / forget what I said about Mia | forgets those facts and says what it forgot |
| forget everything / wipe your memory | asks "Are you sure, sir?" first; only a clear yes erases its memory |
| remember this face / learn this person / meet my friend | asks for a name ("his name is John" works) and saves the face. "cancel" or "never mind" to stop |
| who is this / do you know who that is / do you recognize me | says who it sees |
| how many people do you see / how many people are here | counts faces |
| what do you see / what's in front of you / look around | describes people and objects in front of it |
| goodbye / bye Jarvis / shut down | shuts down |

Only "always listen" and "be quiet" work without the wake word in wake word mode. The other mode phrases need "Jarvis" first, so background talk doesn't switch modes.

Anything else goes to the LLM. It sees the recent conversation, a summary of what came before, and what it remembers about you, so follow-up questions work ("who wrote Harry Potter?" then "when was she born?"), and so do questions like "what do you know about me" or "what did we talk about yesterday".

## Setup

Create a venv and install NVIDIA's Jetson PyTorch wheel first (the normal pip version runs on the CPU only). It has to match the JetPack version: JetPack 6.0 ships cuDNN 8, so use the 2.4.0 build from NVIDIA's `jp/v60` folder. The 2.5.0 build is for JetPack 6.1 and needs cuDNN 9.

```
python3 -m venv venv
wget https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.4.0a0+3bcc3cddb5.nv24.07.16234504-cp310-cp310-linux_aarch64.whl
venv/bin/pip install torch-2.4.0a0+3bcc3cddb5.nv24.07.16234504-cp310-cp310-linux_aarch64.whl
```

This torch also needs cuSPARSELt (the `cusparselt-local-tegra-repo` .deb), which installs into a folder the linker doesn't search. Add it once:

```
echo /usr/lib/aarch64-linux-gnu/libcusparseLt/12 | sudo tee /etc/ld.so.conf.d/cusparselt.conf
sudo ldconfig
```

NVIDIA's torch 2.4 is built against numpy 1.x, so numpy has to stay below 2 (and opencv-python below 4.12, which needs numpy 2). Install Piper with `--no-deps` so pip leaves onnxruntime alone:

```
venv/bin/pip install --no-deps piper-tts
venv/bin/pip install "numpy<2" "opencv-python<4.12" pathvalidate scipy soundfile openai-whisper ollama sounddevice pyserial onnxruntime requests huggingface_hub
```

`huggingface_hub` is used to download the Jarvis voice on first start.

Install Ollama and pull the model:

```
ollama pull qwen2.5:0.5b
ollama pull all-minilm
```

`all-minilm` is a small embedding model (~46 MB on disk, ~27 MB in memory) that JARVIS's memory uses to find what's relevant. If it's missing, JARVIS tries to download it itself and matches by keywords until then.

The model files aren't in the repo, so you need to download them and put them here:

```
FRIDAY-v2/
  models/
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
    yolo11n.onnx
    piper/
      en_US-amy-medium.onnx        (fallback voice)
      en_US-amy-medium.onnx.json
      jarvis/                      (downloaded automatically)
```

- Piper Jarvis voice (medium quality): https://huggingface.co/jgkawell/jarvis. You don't need to download it yourself: on first start, if it's missing, JARVIS downloads it into `models/piper/jarvis/` with huggingface_hub. It only fetches the medium model and its .json (about 61 MB), not the whole 1.9 GB repo. To get it ahead of time, run `venv/bin/hf download jgkawell/jarvis en/en_GB/jarvis/medium/jarvis-medium.onnx en/en_GB/jarvis/medium/jarvis-medium.onnx.json --local-dir models/piper/jarvis`. The voice files are not included in the repo (`models/` is in .gitignore). The voice is set with `TTS_MODEL` in config.py.
- Piper Amy voice (fallback): https://huggingface.co/rhasspy/piper-voices/tree/v1.0.0/en/en_US/amy/medium. Used if the Jarvis voice is missing and can't be downloaded (e.g. no internet), so JARVIS still starts offline. Set with `TTS_FALLBACK_MODEL` in config.py.

- YuNet and SFace: https://github.com/opencv/opencv_zoo
- YOLO11n: exported from Ultralytics with `yolo export model=yolo11n.pt format=onnx`

If yolo11n.onnx is missing it still runs, it just says object detection isn't available.

### Camera device

The webcam's `/dev/videoN` number can change after a reboot or a USB reconnect, so JARVIS opens it by its permanent name instead. To find yours:

```
ls -l /dev/v4l/by-id/
```

or run `venv/bin/python camera_index_check.py`, which also shows which `/dev/videoN` each name points to. Use the entry ending in `-video-index0` (`-index1` is a metadata node and can't capture), and put the full path in `CAMERA_DEVICE` in config.py:

```
CAMERA_DEVICE = "/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_200901010001-video-index0"
```

If that device is missing, JARVIS tries any other webcam in `/dev/v4l/by-id/`, then the indexes in `CAMERA_FALLBACK_INDEXES`. If the camera drops out while running, JARVIS reconnects to it by itself (see `CAMERA_RECONNECT_FAILURES` and `CAMERA_RECONNECT_DELAY`).

Then run:

```
venv/bin/python main.py
```

Ctrl+C or "goodbye" to stop. memory.json, faces.json and jarvis_memory.db get created on their own.

Settings like the assistant's name, the wake word, what it calls you, mic name and sensitivity, and the Arduino port are all in config.py.

### If a USB device drops out

The camera and microphone can be unplugged or crash while JARVIS runs: it keeps going, still answers typed text, and reconnects by itself. Ctrl+C always works; if something hangs while shutting down, JARVIS quits after 10 seconds, or at once if you press Ctrl+C again.

On the Jetson the whole USB controller can also crash, which takes the camera, mic, Arduino and Bluetooth with it (`journalctl -k` shows "xHCI host controller not responding, assume dead"). Only root can restart it, so install the small service that does that (once):

```
sudo system/install.sh
```

It also keeps the webcam from being suspended. `sudo system/install.sh remove` undoes it. The service is made for the Orin Nano developer kit, which has a built-in USB hub; it takes a USB controller without any device as crashed.

### Terminal and typing

The terminal is split up so nothing overwrites anything: the log scrolls at the top, below it the mic level, the camera (face count) and the current state each have their own row, and the bottom row is for typing.

Type a message and press Enter. Typed text never needs the wake word, and all the voice commands work. Replies are printed and spoken. While JARVIS is busy you can keep typing; messages are answered in order. If you press Enter while the mic is recording, that recording is dropped and your text is answered first. The arrow keys, Home/End, Ctrl+U (clear) and Ctrl+W (delete a word) work, and up/down bring back earlier messages.

This needs a real terminal of at least 9 rows. If the output goes to a file or JARVIS runs as a service, it prints normally and only listens by voice.

### Live camera view

You can watch what JARVIS sees in a browser. Connect a laptop to the Jetson with a USB-C cable and open:

```
http://192.168.55.1:8080
```

This is the way with the lowest delay, and it works without Wi-Fi. By default the view is only reachable over the cable. The USB address appears when the cable is first plugged in after a boot, so plug it in before starting JARVIS; after that it can be unplugged and plugged back in.

The link in the bottom right corner turns the overlay (face names, object boxes, current state) on and off. `/snapshot.jpg` gives a single picture. Add `?overlay=0` or `?overlay=1` to `/snapshot.jpg` or `/stream.mjpg` to choose.

To also watch over Wi-Fi or Tailscale, change these in config.py:

```
STREAM_BIND = "0.0.0.0"
STREAM_PASSWORD = "something long"
```

Always set a password in that case, otherwise anyone on those networks can watch your camera. The browser asks for it once; the user name is `jarvis`. The connection is plain HTTP, so on a Wi-Fi network you don't trust, use the Tailscale address (Tailscale encrypts it). JARVIS prints the addresses to open when it starts. config.py is in git, so don't push your password to GitHub.

The other `STREAM_` settings in config.py set the port, frame rate, JPEG quality, mirroring and the default overlay. `STREAM_ENABLED = False` turns the live view off.

#### Open the camera view automatically

`laptop/open_camera_view.py` runs on the laptop. It waits for JARVIS and opens the camera view in the browser as soon as JARVIS starts, and again every time JARVIS is restarted. It only needs Python 3, no packages. Copy it to the laptop and run:

```
python open_camera_view.py
```

For Wi-Fi or Tailscale, pass the address: `python open_camera_view.py http://IP:8080`.

To have it running all the time, start it when you log in:

- Windows: press Win+R, type `shell:startup`, and in that folder create `jarvis-view.bat` containing `start "" pythonw C:\path\to\open_camera_view.py` (pythonw runs it without a console window).
- macOS: create `jarvis-view.command` containing `python3 /path/to/open_camera_view.py`, make it executable (`chmod +x jarvis-view.command`), and add it in System Settings > General > Login Items.
- Linux: add `python3 /path/to/open_camera_view.py` to your desktop's Startup Applications.

## Memory

JARVIS remembers on its own; there are no commands to learn. It keeps:

- every exchange, spoken or typed, including the answers of built-in commands
- facts about you, picked out of what you say: "I'm building a drone called Atlas", "my cousin's name is Mia", "I have an exam on Friday". When something changes ("my exam moved to Monday") the old fact is updated, not duplicated. Questions and small talk aren't stored as facts.
- a short summary of each conversation

All of it survives restarts. After a break of more than 3 hours (`NEW_CONVERSATION_AFTER`) it starts a new conversation, but still knows what you talked about before and when. With each message it looks up the facts and earlier conversations that are relevant, and uses them when they fit ("how's the Atlas drone going?" works days later). If it doesn't remember something it says so instead of making it up.

The work of learning facts and writing summaries happens in the background after the reply has been spoken, and stops as soon as you talk again, so it never makes JARVIS slower.

Ask about it in your own words: "what do you know about me?", "what did we talk about yesterday?", "what was the project I mentioned?". To forget something: "forget about my exam", "forget what I said about Mia". JARVIS says what it forgot. "Forget everything" asks "Are you sure, sir?" first, and only a clear yes erases its memory.

If exactly one known face is in front of the camera, facts are stored with that person's name. Otherwise they're about you; set `OWNER_NAME` in config.py to use your name instead of "the user".

Where it's stored: `jarvis_memory.db` (SQLite) next to memory.json, readable only by your user. It's in .gitignore together with memory.json and faces.json and all `*.db` files, so it never goes to GitHub. Facts saved with "remember ..." still go to memory.json as before and are copied into the database once.

```
python3 brain.py --stats    # how many exchanges, facts and summaries, and the newest facts
python3 brain.py --reset    # deletes all of JARVIS's memory after you type YES
```

`--reset` deletes jarvis_memory.db (and its -wal/-shm files) only; memory.json and faces.json are left alone. Stop JARVIS first.

Settings in config.py: `CONTEXT_TURNS` (exchanges kept word for word, 6), `FACTS_TOP_K` and `SUMMARIES_TOP_K` (memories added per message), `EMBED_MODEL`, and the similarity thresholds. `MEMORY_DEBUG = True` prints how long each lookup takes.

### Reply length

Replies are as long as they need to be: one short sentence for simple things, up to four when explaining something or talking about what it remembers. The reply is streamed from Ollama and JARVIS starts speaking as soon as the first sentence is complete, so longer replies don't make it slower to answer. The log shows how long the first sentence and the whole reply took. Upper limits in config.py: `LLM_MAX_SENTENCES = 4` and `LLM_MAX_TOKENS = 120`.

## Interrupting JARVIS

Just start talking while JARVIS speaks. It pauses, checks within about a second that it was you and not its own voice coming back from the speaker, then stops and handles what you said as the next command, without the wake word. Saying only "stop", "wait", "enough", "quiet" or "never mind" makes it go quiet without answering. If it was only its own echo, it carries on where it paused. This works for LLM answers, built-in replies and "Yes, sir?", but not while the mic is switched off. An interrupted reply is remembered with only the part you actually heard.

At startup JARVIS says "All systems online, sir." and measures how loud its own voice is in the mic; the log shows the measured level and the trigger level. If the mic isn't on yet, it measures during the first reply instead.

If it interrupts itself, or doesn't react when you talk over it, tune these in config.py:

- `BARGE_IN_MARGIN_DB` (6): how much louder than its own voice you must be. Higher if it interrupts itself, lower if it doesn't react.
- `BARGE_IN_DB` (None): a fixed trigger level in dB instead of calibrating. The log's mic level row uses the same scale.
- `BARGE_IN_MIN_MS` (250): how long you must be loud; coughs and clicks are shorter.
- `BARGE_IN_IGNORE_START_MS` (200): ignored when each sentence starts playing (the Bluetooth speaker's start-up noise).
- `BARGE_IN_REQUIRE_WAKEWORD` (False): require "Jarvis" when interrupting.
- `BARGE_IN_ENABLED` (True): False turns it off; JARVIS then doesn't listen while it speaks.
- `BARGE_IN_ECHO_CANCEL` (False): loads PulseAudio's echo canceller (`module-echo-cancel`, WebRTC) while JARVIS runs and unloads it when it stops; nothing is changed permanently. The mic is then recorded through PulseAudio (`parecord`) instead of straight from ALSA, and the Bluetooth speaker must be connected before JARVIS starts. Levels can differ from the normal ALSA path (PulseAudio's input volume for the mic applies), so check `MIN_VOLUME` and `SILENCE_THRESHOLD` if you turn it on. It hasn't been tested with the speaker yet.

## Files

- main.py: startup, the main loop and cleanup
- config.py: settings
- audio_input.py: mic, recording and Whisper
- tts.py: Piper voice output
- ui.py: terminal layout and text input
- shutdown.py: makes Ctrl+C work even when something hangs
- llm.py: Ollama
- commands.py: the built-in commands
- memory.py: remember / recall (memory.json)
- brain.py: conversation memory (jarvis_memory.db), `--stats` and `--reset`
- barge_in.py: interrupting JARVIS while it speaks
- camera.py: webcam and face recognition
- objects.py: YOLO object detection
- stream.py: live camera view in the browser
- arduino.py: serial connection to the Arduino
- laptop/open_camera_view.py: runs on the laptop and opens the camera view when JARVIS starts
- test_describe_scene.py: test for the "what do you see" sentences, no hardware needed
- test_stream.py: test for the live camera view, no camera needed
- test_recovery.py: test for losing USB devices, typing and Ctrl+C, no hardware needed
- test_brain.py: test for the memory and reply streaming, no Ollama needed (uses a database in /tmp)
- test_barge_in.py: test for interrupting JARVIS, with fake mic levels and transcriptions
- system/: service that restarts a crashed USB controller, and its installer
- camera_index_check.py: lists the cameras' permanent /dev/v4l/by-id names and which camera index works
- drop_caches.sh: frees up RAM on the Jetson

## To do

- More flexible wake word, like "Hey Jarvis"
- Better name handling when saving faces
- requirements.txt
- Upload the Arduino code