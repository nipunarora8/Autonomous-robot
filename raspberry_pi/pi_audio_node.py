#!/usr/bin/env python3
"""
pi_audio_node.py — ROS 2 Audio Publisher (Run on Raspberry Pi)
==============================================================
Captures audio from the Pi's microphone and publishes it as base64-encoded
chunks over a roslibpy WebSocket.

Prerequisites on Pi:
  sudo apt install python3-pyaudio
  pip install roslibpy numpy pyaudio
"""

import roslibpy
import pyaudio
import numpy as np
import base64
import threading
import time

_is_speaking = False
_speaking_lock = threading.Lock()

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
ROS_BRIDGE_IP = '127.0.0.1'  
ROS_BRIDGE_PORT = 9090

# HARDWARE CAPTURE SETTINGS (Must match what the I2S mic supports)
HW_RATE = 48000
HW_CHANNELS = 2

# WHISPER REQUIRED SETTINGS
TARGET_RATE = 16000
BLOCK_DURATION = 0.5         # Publish chunks every 0.5 seconds
CHUNK = int(HW_RATE * BLOCK_DURATION)

# ─────────────────────────────────────────────
#  ROS 2 SETUP
# ─────────────────────────────────────────────
print(f"[ROS2] Connecting to rosbridge at {ROS_BRIDGE_IP}:{ROS_BRIDGE_PORT}...")
try:
    client = roslibpy.Ros(host=ROS_BRIDGE_IP, port=ROS_BRIDGE_PORT)
    client.run()
except Exception as e:
    print(f"FAILED to connect to rosbridge: {e}")
    exit(1)

audio_pub = roslibpy.Topic(client, '/audio_raw', 'std_msgs/msg/String')
print("[ROS2] Connected. Publishing audio to /audio_raw")

# ─────────────────────────────────────────────
#  AUDIO SETUP & DEVICE SELECTION
# ─────────────────────────────────────────────
pa = pyaudio.PyAudio()

# Find the NB3 "MAX" microphone
device_index = None
print("\n[MIC] Available Input Devices:")
for i in range(pa.get_device_count()):
    info = pa.get_device_info_by_index(i)
    if info.get('maxInputChannels', 0) > 0:
        name = info.get('name', '')
        print(f"  [{i}] {name}")
        if device_index is None or "MAX" in name.upper() or "USB" in name.upper() or "snd_rpi" in name.lower():
            device_index = i

if device_index is None:
    # Fallback to default if somehow none matched
    try:
        device_index = pa.get_default_input_device_info()['index']
        print(f"\n[MIC] Falling back to default device [{device_index}]")
    except IOError:
        print("FAILED: No input devices found!")
        exit(1)
else:
    dev_name = pa.get_device_info_by_index(device_index)['name']
    print(f"\n[MIC] Auto-selected device [{device_index}]: {dev_name}")

# ─────────────────────────────────────────────
#  AUDIO CALLBACK (INPUT)
# ─────────────────────────────────────────────
def audio_callback(in_data, frame_count, time_info, status):
    global _is_speaking
    
    # 0. MUTE MIC DURING SPEECH (Prevent Echo)
    if _is_speaking:
        return (in_data, pyaudio.paContinue)

    if status:
        print(f"[Audio Status] {status}")
    
    # 1. Read Int32 data from I2S mic
    audio_int32 = np.frombuffer(in_data, dtype=np.int32)
    
    # 2. Reshape to separate channels: (frames, 2)
    audio_stereo = audio_int32.reshape(-1, HW_CHANNELS)
    
    # 3. Use ONLY the Left Channel. Averaging two I2S mics on a Pi often 
    # causes phase static if one is slightly delayed/ws-shifted.
    audio_mono = audio_stereo[:, 0]
    
    # 4. Remove DC offset by shifting the waveform exactly to 0
    audio_mono = audio_mono - audio_mono.mean()
    
    # 5. Convert Int32 to Float32.
    # The hardware is 24-bit right-aligned in 32-bit.
    # Dividing by 2^25 (33,554,432.0) applies a 64x software gain.
    audio_float32 = audio_mono.astype(np.float32) / 33554432.0
    
    # 6. Hard clip the values to prevent loud noises from digitally distorting
    audio_float32 = np.clip(audio_float32, -1.0, 1.0)
    
    # 7. Downsample from 48000Hz to 16000Hz (take every 3rd sample)
    audio_16k = audio_float32[::3]
    
    # 6. Convert to base64 and publish
    b64_string = base64.b64encode(audio_16k.tobytes()).decode('ascii')
    
    try:
        audio_pub.publish(roslibpy.Message({'data': b64_string}))
    except Exception as e:
        print(f"[Publish Error] {e}")
        
    return (in_data, pyaudio.paContinue)

# ─────────────────────────────────────────────
#  AUDIO OUTPUT (SPEAKER)
# ─────────────────────────────────────────────
# Open a secondary PyAudio stream just for the speaker
out_stream = pa.open(format=pyaudio.paInt32,
                     channels=HW_CHANNELS,
                     rate=HW_RATE,
                     output=True,
                     output_device_index=device_index)

def tts_callback(message):
    """
    Called when the Mac sends TTS audio to be played.
    The Mac sends 16000Hz Float32 Mono. We must convert it
    to 48000Hz S32_LE Stereo for the MAX98357A chip.
    """
    global _is_speaking
    
    try:
        # 1. Decode base64 -> Float32 Mono 16kHz
        audio_bytes = base64.b64decode(message['data'])
        audio_16k = np.frombuffer(audio_bytes, dtype=np.float32)
        
        # 2. Upsample to 48kHz (Repeat each sample 3 times)
        audio_48k = np.repeat(audio_16k, 3)
        
        # 3. Convert Float32 (-1.0 to 1.0) to Int32
        # Apply a small volume boost (e.g., * 0.5 to avoid clipping)
        float_scaled = np.clip(audio_48k * 0.8, -1.0, 1.0)
        audio_int32 = (float_scaled * 2147483647.0).astype(np.int32)
        
        # 4. Convert Mono to Stereo (Duplicate the channel)
        audio_stereo = np.column_stack((audio_int32, audio_int32)).flatten()
        
        # 5. Play it!
        with _speaking_lock:
            _is_speaking = True
            
        print("[SPEAKER] Playing TTS Audio...")
        out_stream.write(audio_stereo.tobytes())
        
        # 6. Wait for echo to settle
        time.sleep(0.2)
        
        with _speaking_lock:
            _is_speaking = False
            
    except Exception as e:
        print(f"[SPEAKER] Playback Error: {e}")
        with _speaking_lock:
            _is_speaking = False

# Subscribe to robot_voice topic
voice_sub = roslibpy.Topic(client, '/robot_voice', 'std_msgs/msg/String')
voice_sub.subscribe(tts_callback)
print("[ROS2] Subscribed to /robot_voice for TTS playback")

# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────
print(f"[MIC] Starting I2S stream (Capture: {HW_RATE}Hz {HW_CHANNELS}ch -> Publish: {TARGET_RATE}Hz 1ch)...")
try:
    in_stream = pa.open(format=pyaudio.paInt32,
                     channels=HW_CHANNELS,
                     rate=HW_RATE,
                     input=True,
                     input_device_index=device_index,
                     frames_per_buffer=CHUNK,
                     stream_callback=audio_callback)
                     
    in_stream.start_stream()
    print("[MIC] Streaming live audio. Press Ctrl+C to stop.")
    
    while in_stream.is_active():
        import time
        time.sleep(1)
            
except KeyboardInterrupt:
    print("\n[MIC] Stopping...")
finally:
    if 'in_stream' in locals():
        in_stream.stop_stream()
        in_stream.close()
    if 'out_stream' in locals():
        out_stream.stop_stream()
        out_stream.close()
    pa.terminate()
    client.terminate()
    print("Done.")
