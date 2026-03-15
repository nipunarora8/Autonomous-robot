#!/usr/bin/env python3
"""
robot_agent.py — Voice-controlled AI Robot Agent
=================================================
Speaks a command → Whisper transcribes → Ollama LLM extracts target →
YOLO tracks target → motors follow it.

Architecture (threads):
  1. VAD Recorder thread  — captures mic audio, detects speech, enqueues chunks
  2. LLM Worker thread    — transcribes (Whisper) + parses command (Ollama)
  3. Main loop            — YOLO vision + motor control (reads shared TARGET_CLASS)

ROS2 topics used:
  SUB  /image_raw/compressed  — camera feed from Pi
  PUB  /robot_commands        — motor commands to Arduino
  PUB  /voice_command         — publishes spoken target name (for learning / logging)
"""

import roslibpy
import base64, threading, queue, time, numpy as np, cv2
from ultralytics import YOLO
import ollama
from faster_whisper import WhisperModel

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
PI_IP = '192.168.179.141'

# Motor calibration (from vision_test.py)
L_FORWARD_VAL   = 70    # L motor inverted: <90 = forward
R_FORWARD_VAL   = 110   # R motor normal:   >90 = forward
DEADZONE        = 20    # px — ignore errors smaller than this
STEER_P         = 0.05  # turn sensitivity
MIN_TURN_OFFSET = 10    # min servo offset that actually moves (~dead-band)

# YOLO
CONFIDENCE = 0.4
CLOSE_PX   = 1500  # bounding-box width where robot stops / backs up (Scaled for 1080p)
FAR_PX     = 800   # bounding-box width below which robot moves forward (Scaled for 1080p)

# Voice / STT
SAMPLE_RATE    = 16000   # Hz — required by Whisper
CHANNELS       = 1
BLOCK_DURATION = 0.03    # seconds per audio block
ENERGY_THRESH  = 0.02    # RMS energy to detect speech start (restored to normal level)
SILENCE_SECS   = 1.0     # seconds of silence to close utterance
MIN_SPEECH_SECS = 0.5    # ignore clips shorter than this
MAX_SPEECH_SECS = 6.0    # force cutoff if utterance exceeds this (prevents Endless Listening delays)

# Ollama
OLLAMA_MODEL = 'gemma3:1b'

# Objects YOLO can track (COCO class IDs)
TRACKABLE = {
    "person": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "cat": 15, "dog": 16,
    "bag": 24, "handbag": 26, "ball": 32,
    "bottle": 39, "cup": 41,
    "chair": 56, "couch": 57, "bed": 59,
    "laptop": 63, "mouse": 64, "keyboard": 66,
    "phone": 67, "book": 73, "scissors": 76,
}
OBJECT_NAMES = list(TRACKABLE.keys())

# ─────────────────────────────────────────────
#  SHARED STATE  (thread-safe)
# ─────────────────────────────────────────────
_state_lock      = threading.Lock()
_target_class    = -1          # default: none (stopped)
_target_name     = "none"
_mic_status      = "Idle"      # "Idle" | "Listening" | "Processing"
_latest_image    = None

def get_target():
    with _state_lock:
        return _target_class, _target_name

def set_target(class_id: int, name: str):
    global _target_class, _target_name
    with _state_lock:
        _target_class = class_id
        _target_name  = name

def set_mic_status(s: str):
    global _mic_status
    with _state_lock:
        _mic_status = s

def get_mic_status():
    with _state_lock:
        return _mic_status

def set_image(img):
    global _latest_image
    with _state_lock:
        _latest_image = img

def get_image():
    with _state_lock:
        return _latest_image

# ─────────────────────────────────────────────
#  ROS2 (via roslibpy)
# ─────────────────────────────────────────────
client   = roslibpy.Ros(host=PI_IP, port=9090)
cmd_pub  = None   # motor commands
voice_pub = None  # voice commands (educational — shows pub/sub pattern)

def image_callback(message):
    try:
        img_data = base64.b64decode(message['data'])
        np_arr   = np.frombuffer(img_data, np.uint8)
        img      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is not None:
            set_image(img)
    except:
        pass

# ros_setup() has been moved down below the audio_callback definition.

def send_motor(motor: str, val: int):
    val = max(0, min(180, int(val)))
    if cmd_pub:
        cmd_pub.publish(roslibpy.Message({'data': f"{motor}{val}\n"}))

def publish_voice_command(name: str):
    """Publishes target name to /voice_command — good ROS2 pub/sub learning example."""
    if voice_pub:
        voice_pub.publish(roslibpy.Message({'data': name}))

# ─────────────────────────────────────────────
#  AUDIO SUBSCRIBER & VAD LOGIC
# ─────────────────────────────────────────────
audio_queue: queue.Queue = queue.Queue()
_vad_buffer = []
_vad_speaking = False
_vad_silence_buf = 0.0

def audio_callback(message):
    """
    Called whenever pi_audio_node.py publishes a chunk to /audio_raw.
    Reconstructs the float32 array and runs VAD.
    """
    global _vad_buffer, _vad_speaking, _vad_silence_buf

    try:
        b64_string = message['data']
        audio_bytes = base64.b64decode(b64_string)
        indata = np.frombuffer(audio_bytes, dtype=np.float32)
    except Exception as e:
        print(f"[VAD Decoder] Error decoding audio: {e}")
        return

    rms = float(np.sqrt(np.mean(indata ** 2)))

    if rms > ENERGY_THRESH:
        _vad_speaking = True
        _vad_silence_buf = 0.0
        _vad_buffer.append(indata.copy())
        set_mic_status("Listening")
        
        # Check if we've exceeded the absolute maximum duration
        current_dur = sum(len(b) for b in _vad_buffer) / SAMPLE_RATE
        if current_dur >= MAX_SPEECH_SECS:
            audio_chunk = np.concatenate(_vad_buffer, axis=0).flatten()
            audio_queue.put(audio_chunk)
            _vad_buffer = []
            _vad_speaking = False
            set_mic_status("Processing")
            
    elif _vad_speaking:
        _vad_buffer.append(indata.copy())
        duration = len(indata) / SAMPLE_RATE
        _vad_silence_buf += duration
        
        if _vad_silence_buf >= SILENCE_SECS:
            # End of utterance
            audio_chunk = np.concatenate(_vad_buffer, axis=0).flatten()
            if len(audio_chunk) / SAMPLE_RATE >= MIN_SPEECH_SECS:
                audio_queue.put(audio_chunk)
            
            _vad_buffer = []
            _vad_speaking = False
            _vad_silence_buf = 0.0
            set_mic_status("Processing")
    else:
        set_mic_status("Idle")

def ros_setup():
    global cmd_pub, voice_pub
    client.run()
    
    # Camera subscription
    listener = roslibpy.Topic(client, '/image_raw/compressed', 'sensor_msgs/msg/CompressedImage')
    listener.subscribe(image_callback)
    
    # Audio subscription
    audio_sub = roslibpy.Topic(client, '/audio_raw', 'std_msgs/msg/String')
    audio_sub.subscribe(audio_callback)
    
    # Publishers
    cmd_pub   = roslibpy.Topic(client, '/robot_commands',  'std_msgs/msg/String')
    voice_pub = roslibpy.Topic(client, '/voice_command',   'std_msgs/msg/String')
    print("[ROS2] Connected. Subscribed to: /image_raw/compressed, /audio_raw")
    print("[ROS2] Target changes published to: /voice_command")
#  THREAD 2: Whisper STT + Ollama LLM + TTS
# ─────────────────────────────────────────────
whisper_model = None  # loaded lazily in thread
tts_queue = queue.Queue()

LLM_PROMPT = """\
You are a robot controller. Given a voice command, output ONLY the object name to track \
from this list: [{objects}]. If the command says stop, output "none". \
If nothing matches, output "none". Do not explain. Command: "{{cmd}}" """.format(
    objects=", ".join(OBJECT_NAMES)
)

def tts_worker():
    """Generates audio for TTS and publishes it to the Pi."""
    import os
    import wave
    
    while True:
        try:
            text = tts_queue.get()
            
            # 1. Use macOS native `say` and convert directly to exactly 16000Hz WAV
            # bypassing pyttsx3 AIFF/RIFF issues and resampling errors!
            tmp_aiff = "/tmp/robot_tts.aiff"
            tmp_wav = "/tmp/robot_tts.wav"
            
            # Generate AIFF
            os.system(f'say -v Alex "{text}" -o {tmp_aiff}')
            # Convert to EXACTLY 16kHz mono WAV using Apple's afconvert
            os.system(f'afconvert -f WAVE -c 1 -d LEI16@16000 {tmp_aiff} {tmp_wav}')
            
            # 2. Read the guaranteed 16000Hz mono wav file
            with wave.open(tmp_wav, 'rb') as wf:
                frames = wf.readframes(wf.getnframes())
                audio_data = np.frombuffer(frames, dtype=np.int16)
                
                # Convert to Float32
                audio_float32 = audio_data.astype(np.float32) / 32768.0
                
                # 3. Base64 and publish to Pi
                b64_string = base64.b64encode(audio_float32.tobytes()).decode('ascii')
                voice_pub = roslibpy.Topic(client, '/robot_voice', 'std_msgs/msg/String')
                voice_pub.publish(roslibpy.Message({'data': b64_string}))
                
        except Exception as e:
            print(f"[TTS] Error generating/sending audio: {e}")

def llm_worker():
    global whisper_model
    print("[STT] Loading Whisper tiny model...")
    whisper_model = WhisperModel("tiny", device="auto", compute_type="int8")
    print("[STT] Whisper ready.")
    print(f"[LLM] Using Ollama model: {OLLAMA_MODEL}")

    while True:
        try:
            audio = audio_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        # ── Step 1: Transcribe ──────────────────
        set_mic_status("Transcribing...")
        
        # DEBUG: Save the exact audio Whisper receives so the user can listen to it
        import scipy.io.wavfile as wavfile
        wavfile.write('/tmp/debug_whisper.wav', SAMPLE_RATE, audio)

        segments, _ = whisper_model.transcribe(audio, language="en", beam_size=1)
        transcription = " ".join(seg.text for seg in segments).strip()
        if not transcription:
            set_mic_status("Idle")
            continue
        print(f"[STT] Heard: \"{transcription}\"")

        trans_lower = transcription.lower()
        
        # ── Global Stop Override ────────────────
        if "stop" in trans_lower:
            set_target(-1, "none")
            publish_voice_command("stop")
            print("[AGENT] 🛑 Stop command received.")
            tts_queue.put("Stopping.")
            set_mic_status("Idle")
            time.sleep(1.0) # Grace period to prevent instant re-trigger
            continue

        # ── Wake Word Check ─────────────────────
        if "bro" not in trans_lower and "friend" not in trans_lower:
            print("[STT] Ignored (No wake word).")
            set_mic_status("Idle")
            continue

        # ── Step 2: Ask LLM + TTS ───────────────
        set_mic_status("Thinking...")
        try:
            prompt  = LLM_PROMPT.replace("{cmd}", transcription)
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response["message"]["content"].strip().lower()
            object_name = raw.split()[0].rstrip(".,!?") if raw else "none"
        except Exception as e:
            print(f"[LLM] Error: {e}")
            set_mic_status("Idle")
            continue

        print(f"[LLM] Extracted target: \"{object_name}\"")

        if object_name == "none":
            print("[LLM] No target change.")
            tts_queue.put("I didn't catch that target.")
        elif object_name in TRACKABLE:
            new_id = TRACKABLE[object_name]
            set_target(new_id, object_name)
            publish_voice_command(object_name)
            print(f"[AGENT] 🎯 New target: {object_name} (class {new_id})")
            tts_queue.put(f"Tracking the {object_name}.")
        else:
            print(f"[LLM] '{object_name}' not in trackable list — ignoring.")
            tts_queue.put(f"I don't know how to track a {object_name}.")

        set_mic_status("Idle")

# ─────────────────────────────────────────────
#  MAIN LOOP: YOLO Vision + Motors
# ─────────────────────────────────────────────
def run_vision(yolo_model):
    print("[VISION] YOLO vision loop started.")
    lost_frames = 0
    last_cmds = (90, 90)
    
    while True:
        frame = get_image()
        if frame is None:
            time.sleep(0.01)
            continue

        frame = frame.copy()
        H, W, _ = frame.shape
        CX = W // 2

        target_id, target_name = get_target()
        mic_st = get_mic_status()

        if target_id == -1 or target_id is None:
            send_motor('S', 0)
            msg = "Stopped (Say 'Hey bro, track ...')"
        else:
            results = yolo_model(frame, device='mps', classes=[target_id],
                                 conf=CONFIDENCE, verbose=False)

            if len(results[0].boxes) > 0:
                lost_frames = 0 # reset persistence
                box = results[0].boxes[0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                b_cx = (x1 + x2) / 2
                b_w  = x2 - x1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 80), 2)

                # 1. Calculate Steering Component (Resolution-Aware P-control)
                error = b_cx - CX
                error_pct = error / W # -0.5 to 0.5
                s = 0
                if abs(error) > (W * 0.05): # Deadzone is 5% of screen width
                    s = int(error_pct * 120) # Max steering offset around 60

                # 2. Calculate Forward Velocity Component
                v = 0
                if b_w < FAR_PX:
                    dist_ratio = (FAR_PX - b_w) / FAR_PX
                    v = int(20 + (40 * dist_ratio))
                elif b_w > CLOSE_PX:
                    v = -25

                # 3. Differential Drive Mixing
                l_cmd = 90 - v + s
                r_cmd = 90 + v + s
                last_cmds = (l_cmd, r_cmd)

                send_motor('L', l_cmd)
                send_motor('R', r_cmd)

                if v > 0 and abs(s) > 5:
                    msg = "Curving toward target..."
                elif v > 0:
                    msg = "Chasing..."
                elif abs(s) > 5:
                    msg = "Pivoting..."
                else:
                    msg = "Locked On ✓"
            else:
                lost_frames += 1
                if lost_frames < 4:
                    # PERSISTENCE: Keep driving for a few frames if we lost target due to blur
                    send_motor('L', last_cmds[0])
                    send_motor('R', last_cmds[1])
                    msg = f"Blurry? Keeping last course ({lost_frames})"
                else:
                    send_motor('S', 0)
                    msg = "Searching..."

        # ── HUD overlay ──────────────────────────────────────────
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (W, 65), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, f"Target: {target_name} (class {target_id})",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 80), 2)
        cv2.putText(frame, f"Status: {msg}",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        mic_color = (0, 200, 255) if mic_st != "Idle" else (120, 120, 120)
        cv2.putText(frame, f"Mic: {mic_st}",
                    (W - 220, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mic_color, 1)

        cv2.imshow('Robot AI Agent', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("="*55)
    print("  Robot AI Agent — Voice + Vision + ROS2 + TTS")
    print("  Say: 'track the cat', 'follow the person', etc.")
    print("  Press Q in the video window to quit.")
    print("="*55)

    # ROS2 connection
    ros_setup()

    # Load YOLO
    print("[YOLO] Loading YOLOv8n...")
    yolo = YOLO('yolov8n.pt')
    print(f"[YOLO] Ready. Default target: {_target_name} (class {_target_class})")

    # Start background threads (VAD is now handled by the ROS subscriber callback)
    t_llm = threading.Thread(target=llm_worker,   daemon=True)
    t_llm.start()
    
    t_tts = threading.Thread(target=tts_worker,   daemon=True)
    t_tts.start()

    try:
        run_vision(yolo)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[AGENT] Shutting down...")
        send_motor('S', 0)
        client.terminate()
        cv2.destroyAllWindows()
        print("[AGENT] Done.")
