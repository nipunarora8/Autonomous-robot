import roslibpy
import base64
import numpy as np
import cv2
import time
from ultralytics import YOLO

# --- CONFIGURATION ---
PI_IP = '192.168.179.141'
TARGET_CLASS = 15

# --- MOTOR CALIBRATION ---
# 1. First, find which values move your motors FORWARD.
# If your robot goes backward, swap the numbers (e.g., L=110, R=70).
L_FORWARD_VAL = 70   # L motor is inverted: <90 = forward
R_FORWARD_VAL = 110  # R motor is normal:   >90 = forward

# 2. TUNING
DEADZONE = 40
STEER_P = 0.05      # Turn speed — lower = gentler, less overshoot
MIN_TURN_OFFSET = 10 # Min servo offset that actually causes movement (anything less = stall)
FORWARD_BOOST = 15  # Forward speed power

latest_image = None
client = roslibpy.Ros(host=PI_IP, port=9090)

def image_callback(message):
    global latest_image
    try:
        img_data = base64.b64decode(message['data'])
        np_arr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is not None: latest_image = img
    except: pass

client.run()
listener = roslibpy.Topic(client, '/image_raw/compressed', 'sensor_msgs/msg/CompressedImage')
listener.subscribe(image_callback)
cmd_pub = roslibpy.Topic(client, '/robot_commands', 'std_msgs/msg/String')

def send_motor(motor, val):
    # Ensure value is clamped between 0 and 180 for servo safety
    val = max(0, min(180, int(val)))
    cmd_pub.publish(roslibpy.Message({'data': f"{motor}{val}\n"}))

print("AI Agent Ready. Calibration: L_FWD={} R_FWD={}".format(L_FORWARD_VAL, R_FORWARD_VAL))

model = YOLO('yolov8n.pt')

try:
    while True:
        if latest_image is not None:
            frame = latest_image.copy()
            H, W, _ = frame.shape
            CX = W // 2
            results = model(frame, device='mps', classes=[TARGET_CLASS], conf=0.4, verbose=False)

            if len(results[0].boxes) > 0:
                box = results[0].boxes[0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                b_cx = (x1 + x2) / 2
                b_w = x2 - x1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                error = b_cx - CX
                
                # A. PIVOT TO CENTER (Left/Right)
                if abs(error) > DEADZONE:
                    offset = int(error * STEER_P)
                    if abs(offset) >= MIN_TURN_OFFSET:
                        # Offset is large enough for servos to act on — pivot toward object
                        send_motor('L', 90 + offset)
                        send_motor('R', 90 + offset)
                        msg = f"Centering... Offset: {offset}"
                    else:
                        # Offset too small for servo — object is nearly centered, just go forward
                        send_motor('L', L_FORWARD_VAL)
                        send_motor('R', R_FORWARD_VAL)
                        msg = f"Moving Forward"
                
                # B. MOVE FORWARD (Centered but far)
                elif b_w < 280:
                    send_motor('L', L_FORWARD_VAL)
                    send_motor('R', R_FORWARD_VAL)
                    msg = "Moving Forward"
                
                # C. TOO CLOSE
                elif b_w > 450:
                    # Backward is just the opposite of forward
                    send_motor('L', 180 - L_FORWARD_VAL)
                    send_motor('R', 180 - R_FORWARD_VAL)
                    msg = "Too Close! Backing up."
                
                else:
                    send_motor('S', 0)
                    msg = "Locked On"
            else:
                send_motor('S', 0)
                msg = "Searching..."

            cv2.putText(frame, msg, (10, 50), 1, 2, (0, 255, 0), 2)
            cv2.imshow('Final AI Agent', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        else:
            time.sleep(0.01)

except KeyboardInterrupt:
    pass
finally:
    send_motor('S', 0)
    client.terminate()
    cv2.destroyAllWindows()