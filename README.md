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
- Remembers simple facts you tell it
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
| remember this face / learn this person / meet my friend | asks for a name ("his name is John" works) and saves the face. "cancel" or "never mind" to stop |
| who is this / do you know who that is / do you recognize me | says who it sees |
| how many people do you see / how many people are here | counts faces |
| what do you see / what's in front of you / look around | describes people and objects in front of it |
| goodbye / bye Jarvis / shut down | shuts down |

Only "always listen" and "be quiet" work without the wake word in wake word mode. The other mode phrases need "Jarvis" first, so background talk doesn't switch modes.

Anything else goes to the LLM. It sees the last few exchanges and your saved facts, so follow-up questions work ("who wrote Harry Potter?" then "when was she born?").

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
```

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

Ctrl+C or "goodbye" to stop. memory.json and faces.json get created on their own.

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

## Files

- main.py: startup, the main loop and cleanup
- config.py: settings
- audio_input.py: mic, recording and Whisper
- tts.py: Piper voice output
- ui.py: terminal layout and text input
- shutdown.py: makes Ctrl+C work even when something hangs
- llm.py: Ollama
- commands.py: the built-in commands
- memory.py: remember / recall
- camera.py: webcam and face recognition
- objects.py: YOLO object detection
- stream.py: live camera view in the browser
- arduino.py: serial connection to the Arduino
- laptop/open_camera_view.py: runs on the laptop and opens the camera view when JARVIS starts
- test_describe_scene.py: test for the "what do you see" sentences, no hardware needed
- test_stream.py: test for the live camera view, no camera needed
- test_recovery.py: test for losing USB devices, typing and Ctrl+C, no hardware needed
- system/: service that restarts a crashed USB controller, and its installer
- camera_index_check.py: lists the cameras' permanent /dev/v4l/by-id names and which camera index works
- drop_caches.sh: frees up RAM on the Jetson

## To do

- Conversation memory for the LLM
- Longer replies (they get cut off right now)
- More flexible wake word, like "Hey Jarvis"
- Better name handling when saving faces
- requirements.txt
- Upload the Arduino code