"""
Driver Drowsiness Detection System - live demo
Muskan Harsh (23ERWCS055)

How it works (same pipeline as the report):
 1. Read frames from the webcam (OpenCV VideoCapture)
 2. Grayscale + histogram equalisation
 3. Detect the face with a Haar cascade
 4. Detect eyes in the UPPER HALF of the face with a Haar cascade
 5. Eye state:
      - if drowsiness_model.pkl (trained KNN) is in this folder -> KNN on 24x24 eye crops
      - otherwise -> eyes found by the open-eye cascade = OPEN, no eyes found = CLOSED
 6. Count consecutive "closed" frames; above THRESHOLD -> alarm + red alert banner

Install once:   pip install opencv-python numpy
Run:            python drowsiness_demo.py
Quit:           press  q
"""
import os, sys, time, threading, pickle
import cv2
import numpy as np

THRESHOLD = 10          # consecutive drowsy frames (~0.5 s at 20 fps)
MODEL_FILE = "drowsiness_model.pkl"

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

knn = None
if os.path.exists(MODEL_FILE):
    try:
        knn = pickle.load(open(MODEL_FILE, "rb"))
        print("Loaded KNN model:", MODEL_FILE)
    except Exception as e:
        print("Could not load model, using cascade mode:", e)
else:
    print("No", MODEL_FILE, "found - using cascade eye-state mode")

# ---------------- alarm ----------------
alarm_on = False
def _beep_loop():
    global alarm_on
    while alarm_on:
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.Beep(2500, 400)
            else:
                sys.stdout.write("\a"); sys.stdout.flush(); time.sleep(0.4)
        except Exception:
            time.sleep(0.4)

def start_alarm():
    global alarm_on
    if not alarm_on:
        alarm_on = True
        threading.Thread(target=_beep_loop, daemon=True).start()

def stop_alarm():
    global alarm_on
    alarm_on = False

# ---------------- helpers ----------------
def preprocess(eye_gray):
    eye = cv2.resize(eye_gray, (24, 24)).astype("float32") / 255.0
    return eye.flatten().reshape(1, -1)

def eye_closed_knn(eye_gray):
    pred = knn.predict(preprocess(eye_gray))[0]
    return str(pred).lower() in ("1", "drowsy", "closed")

def put(img, text, org, scale, color, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

# ---------------- main loop ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open the webcam. Close other apps using the camera and try again.")
    sys.exit(1)

count, prev = 0, time.time()
print("Running... press q to quit")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
    state = "NO FACE"

    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])      # largest face = driver
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 140, 0), 2)
        top = gray[y:y + h // 2, x:x + w]                        # eyes only in upper half
        eyes = eye_cascade.detectMultiScale(top, 1.1, 6, minSize=(w // 10, w // 10))
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]

        if knn is not None and len(eyes):
            closed = [eye_closed_knn(top[ey:ey + eh, ex:ex + ew]) for (ex, ey, ew, eh) in eyes]
            is_closed = all(closed)
        else:
            closed = [False] * len(eyes)
            is_closed = len(eyes) == 0      # open-eye cascade finds no eyes when eyes are shut

        for (ex, ey, ew, eh), c in zip(eyes, closed):
            col = (0, 0, 255) if c else (0, 220, 0)
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), col, 2)
        state = "DROWSY" if is_closed else "AWAKE"

    count = count + 1 if state == "DROWSY" else 0

    now = time.time(); fps = 1.0 / max(now - prev, 1e-6); prev = now
    col = (0, 220, 0) if state == "AWAKE" else (0, 0, 255) if state == "DROWSY" else (0, 200, 255)
    put(frame, f"Status: {state}", (15, 35), 0.9, col)
    put(frame, f"Drowsy frames: {count}/{THRESHOLD}", (15, 70), 0.7, (255, 255, 255))
    put(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 120, 35), 0.7, (0, 255, 255))
    put(frame, "Mode: KNN" if knn is not None else "Mode: Haar eye-state", (15, 100), 0.55, (200, 200, 200), 1)

    if count > THRESHOLD:
        start_alarm()
        hh, ww = frame.shape[:2]
        cv2.rectangle(frame, (0, hh - 60), (ww, hh), (0, 0, 220), -1)
        put(frame, "DROWSINESS ALERT!  WAKE UP!", (ww // 2 - 250, hh - 20), 1.0, (255, 255, 255))
    else:
        stop_alarm()

    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

stop_alarm()
cap.release()
cv2.destroyAllWindows()
