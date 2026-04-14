import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math
import os

# ==========================================
# 1. BASIC CONFIGURATION (Student Level)
# ==========================================
CONFIG = {
    "pinch_threshold": 0.04,       # Distance for a "Click"
    "mouse_smoothing": 5,          # Higher = Slower/Smoother
    "frame_reduction": 40,         # Margin area around the camera
    "cooldown": 0.5                # Time between two commands
}

# ==========================================
# 2. GLOBAL SYSTEM STATE
# ==========================================
STATE = {
    "modes": ["ACTIVE", "MOUSE", "DRAW"],
    "current_mode_idx": 0,         
    "current_gesture": "NONE",     
    "last_trigger_time": 0,        
    "plocX": 0, "plocY": 0,        # Previous Mouse Location
    "clocX": 0, "clocY": 0,        # Current Mouse Location
    "px": 0, "py": 0,              # Previous Drawing Point
    "draw_canvas": None            # Virtual Drawing Board
}

# ==========================================
# 3. INITIALIZATIONS
# ==========================================

def initialize_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap

def setup_mediapipe_landmarker():
    model_path = "hand_landmarker.task"
    # Basic download if missing
    if not os.path.exists(model_path):
        import urllib.request
        print("[INFO] Downloading Hands Model...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            model_path
        )
    
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return HandLandmarker.create_from_options(options)

# ==========================================
# 4. GESTURE DETECTION LOGIC
# ==========================================

def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def get_finger_states(landmarks):
    """Returns True/False for each finger being up."""
    # Index, Middle, Ring, Pinky
    i = landmarks[8].y < landmarks[6].y
    m = landmarks[12].y < landmarks[10].y
    r = landmarks[16].y < landmarks[14].y
    p = landmarks[20].y < landmarks[18].y
    # Thumb (Distance from wrist vs IP joint)
    d_tip = calculate_distance((landmarks[4].x, landmarks[4].y), (landmarks[0].x, landmarks[0].y))
    d_ip = calculate_distance((landmarks[3].x, landmarks[3].y), (landmarks[0].x, landmarks[0].y))
    t = d_tip > d_ip
    return t, i, m, r, p

def detect_gesture(landmarks):
    t, i, m, r, p = get_finger_states(landmarks)
    d_ti = calculate_distance((landmarks[4].x, landmarks[4].y), (landmarks[8].x, landmarks[8].y))
    
    # 1. Mode Switch (3 Fingers)
    if i and m and r and not p: return "THREE_FINGERS"
    
    # 1.1 App Switching (4 Fingers)
    if i and m and r and p: return "FOUR_FINGERS"
    
    # 2. Fist (Play/Pause)
    if not (t or i or m or r or p): return "FIST"
    
    # 3. Pointing (Index up, others down)
    if i and not (m or r or p): return "POINT"
    
    # 4. Pinch (Thumb + Index close)
    if d_ti < CONFIG["pinch_threshold"] and not (m or r or p): return "PINCH"
    
    # 5. Volume Control (Gun sign)
    if t and i and not (m or r or p): return "GUN_SIGN"
    
    # 6. Desktop (Shaka)
    if t and p and not (i or m or r): return "SHAKA"

    return "NONE"

# ==========================================
# 5. ACTION EXECUTIONS
# ==========================================

def _can_trigger():
    """Simple cooldown timer"""
    curr = time.time()
    if curr - STATE["last_trigger_time"] > CONFIG["cooldown"]:
        STATE["last_trigger_time"] = curr
        return True
    return False

def execute_mouse(gesture, landmarks, screen_w, screen_h):
    # Map index finger (8) to screen
    x1, y1 = landmarks[8].x * 640, landmarks[8].y * 480
    
    # Linear Interpolation (Mapping camera to screen with margins)
    mx = np.interp(x1, (CONFIG["frame_reduction"], 640 - CONFIG["frame_reduction"]), (0, screen_w))
    my = np.interp(y1, (CONFIG["frame_reduction"], 480 - CONFIG["frame_reduction"]), (0, screen_h))
    
    # Smoothing
    STATE["clocX"] = STATE["plocX"] + (mx - STATE["plocX"]) / CONFIG["mouse_smoothing"]
    STATE["clocY"] = STATE["plocY"] + (my - STATE["plocY"]) / CONFIG["mouse_smoothing"]
    
    # Always move the cursor if hand is in the frame
    pyautogui.moveTo(STATE["clocX"], STATE["clocY"])
        
    if gesture == "PINCH" and _can_trigger():
        pyautogui.click()
        print("[ACTION] Mouse Left Click")
        
    STATE["plocX"], STATE["plocY"] = STATE["clocX"], STATE["clocY"]

def execute_media(gesture):
    if not _can_trigger(): return
    
    if gesture == "FIST": 
        pyautogui.press("space")
        print("[ACTION] Play / Pause")
    elif gesture == "GUN_SIGN":
        pyautogui.press("volumeup")
        print("[ACTION] Volume Up")
    elif gesture == "PINCH":
        pyautogui.press("volumedown")
        print("[ACTION] Volume Down")
    elif gesture == "SHAKA":
        pyautogui.hotkey("win", "d")
        print("[ACTION] Toggle Desktop")
    elif gesture == "FOUR_FINGERS":
        pyautogui.hotkey("alt", "tab")
        print("[ACTION] Switch App")

def execute_drawing(gesture, landmarks):
    w, h = 640, 480
    if STATE["draw_canvas"] is None: 
        STATE["draw_canvas"] = np.zeros((h, w, 3), dtype=np.uint8)
        
    if gesture == "POINT":
        x, y = int(landmarks[8].x * w), int(landmarks[8].y * h)
        if STATE["px"] == 0 and STATE["py"] == 0: 
            STATE["px"], STATE["py"] = x, y
        cv2.line(STATE["draw_canvas"], (STATE["px"], STATE["py"]), (x, y), (255, 0, 255), 8)
        STATE["px"], STATE["py"] = x, y
    else:
        STATE["px"], STATE["py"] = 0, 0
        
    if gesture == "SHAKA" and _can_trigger():
        STATE["draw_canvas"] = np.zeros((h, w, 3), dtype=np.uint8)
        print("[ACTION] Canvas Cleared")

# ==========================================
# 6. MAIN CONTROLLER LOOP
# ==========================================

def main():
    print("-" * 40)
    print("B.TECH PROJECT: GESTURE CONTROLLER")
    print("-" * 40)
    
    pyautogui.FAILSAFE = True
    screen_w, screen_h = pyautogui.size()
    
    cap = initialize_camera()
    landmarker = setup_mediapipe_landmarker()
    last_timestamp = 0
    
    while True:
        success, frame = cap.read()
        if not success: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # MediaPipe Detection
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Strictly increasing timestamp
        timestamp = int(time.time() * 1000)
        if timestamp <= last_timestamp: timestamp = last_timestamp + 1
        last_timestamp = timestamp
        
        results = landmarker.detect_for_video(mp_image, timestamp)
        
        # Process Hand Landmarks
        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            gesture = detect_gesture(landmarks)
            STATE["current_gesture"] = gesture
            
            # Mode Toggling
            if gesture == "THREE_FINGERS" and _can_trigger():
                STATE["current_mode_idx"] = (STATE["current_mode_idx"] + 1) % len(STATE["modes"])
                print(f"[MODE SWAP] New Mode: {STATE['modes'][STATE['current_mode_idx']]}")
            
            # Application Logic
            mode = STATE["modes"][STATE["current_mode_idx"]]
            if mode == "MOUSE":
                execute_mouse(gesture, landmarks, screen_w, screen_h)
            elif mode == "DRAW":
                execute_drawing(gesture, landmarks)
            elif mode == "ACTIVE":
                execute_media(gesture)
                
            # Draw skeleton for Visual Viva
            for lm in landmarks:
                cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0, 255, 0), -1)
        else:
            # Reset state if hand is lost
            STATE["current_gesture"] = "NONE"
            STATE["px"], STATE["py"] = 0, 0
        
        # Merge Drawing Canvas with Webcam
        if STATE["draw_canvas"] is not None:
            gray = cv2.cvtColor(STATE["draw_canvas"], cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
            frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
            canvas_fg = cv2.bitwise_and(STATE["draw_canvas"], STATE["draw_canvas"], mask=mask)
            frame = cv2.add(frame_bg, canvas_fg)
            
        # Display Info on Screen
        cv2.putText(frame, f"MODE: {STATE['modes'][STATE['current_mode_idx']]}", (20, 40), 1, 2, (255, 0, 0), 2)
        cv2.putText(frame, f"GESTURE: {STATE['current_gesture']}", (20, 80), 1, 1.5, (0, 255, 255), 2)
        
        cv2.imshow("Hand Control System - B.Tech Project", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
