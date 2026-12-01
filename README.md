# Driver Drowsiness & Distraction Detection System

Real-time driver monitoring that runs in a web browser with an ordinary webcam. It raises an audio-visual alert when the driver's **eyes stay closed** (drowsiness) or when the driver **looks away from the road**: head turned left, right, up or down, eyes looking sideways, or face out of view (distraction).

**▶ Live demo:** https://YOUR-USERNAME.github.io/driver-drowsiness-detection/
*(Click "Open Camera & Start Detection" and allow camera access. No camera? Click "Demo Mode".)*

![Distraction alert](docs/distracted.png)

---

## What it detects

| State | Trigger | Alert |
|---|---|---|
| 🟢 Attentive | Eyes open and looking ahead; normal blinks | None |
| 🟠 Drowsy – warning | Eyes closed for 0.5 s | Beeping tone + orange banner |
| 🔴 Drowsy – critical | Eyes closed for 1.5 s | Siren + voice *"Wake up!"* |
| 🟣 Distracted – warning | Looking left / right / up / down / away for 2 s | Double chime + purple banner |
| 🔴 Distracted – critical | Looking away for 3.5 s | Buzzer + voice *"Eyes on the road!"* |

Short blinks and quick mirror checks are deliberately ignored, so the system does not raise false alarms during normal driving.

## How it works

```
Webcam frame → Face landmarks (478 points) → Eye openness (EAR) + Head pose & gaze → Timers → Alert
```

1. **Capture:** the webcam streams frames into the browser.
2. **Face landmarks:** Google's MediaPipe Face Landmarker, a pre-trained deep-learning model, finds 478 points on the face, including the irises.
3. **Eye openness:** the **Eye Aspect Ratio (EAR)** is the eye's height divided by its width, from 6 points around each eye. Below 0.21 means the eye is closed.
4. **Head pose and gaze:**
   - *Left / right:* where the nose tip sits between the two cheeks.
   - *Up / down:* how far the nose tip is below the eye line.
   - *Eyes sideways:* where each iris sits between the eye corners.
   - All three are compared with a **2-second calibration** taken while the driver looks straight ahead.
5. **Timers:** closed-eye time and looking-away time are measured in seconds. Crossing a threshold raises the matching alert level.

The **Attention Radar** shows where the driver is looking in real time. Inside the green circle means eyes on the road.

## Run it

- **Online:** open the live demo link above (GitHub Pages serves it over HTTPS, so the camera works).
- **Offline file:** download `index.html` and open it in Chrome or Edge. It needs internet the first time to load the face model.
- **Python / OpenCV version:** see [`python/drowsiness_demo.py`](python/drowsiness_demo.py). It is the original eye-closure detector built with OpenCV Haar cascades and an optional KNN eye-state model.
  ```bash
  pip install opencv-python numpy
  python python/drowsiness_demo.py
  ```

## Tech stack

- HTML, CSS, JavaScript (no build step, a single file)
- MediaPipe Tasks Vision: Face Landmarker
- Web Audio API for alert tones, Web Speech API for voice alerts
- Python, OpenCV, NumPy, Scikit-learn (KNN) for the original desktop version

## Privacy

All processing happens locally in the browser. No video or images are uploaded or stored.

## Limitations and future work

- Works best with the face well lit and facing the camera. Strong backlight, sunglasses and extreme head angles reduce accuracy.
- Ordinary webcams cannot see in the dark. An infrared camera would be needed for night driving.
- Future work: yawning detection, phone-use detection, a CNN eye-state model, and deployment on a Raspberry Pi or a phone mounted in the car.

## Author

**Muskan Harsh**, B.Tech Computer Science & Engineering, Rajasthan College of Engineering for Women, Jaipur
Guide: Dr. Vinod Todwal, Associate Professor, CSE

Licensed under the MIT License.
