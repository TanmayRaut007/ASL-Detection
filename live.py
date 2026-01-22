import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ASln.h5")  # adjust if needed

assert os.path.exists(MODEL_PATH), "❌ Model file not found"

# =========================
# LOAD MODEL
# =========================
print("✅ Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("✅ Model loaded")

# =========================
# AUTO CLASS NAMES (IMPORTANT FIX)
# =========================
NUM_CLASSES = model.output_shape[-1]

# If your dataset had "Blank" class, keep it
if NUM_CLASSES == 27:
    CLASS_NAMES = [
        'A','B','Blank','C','D','E','F','G','H','I','J','K',
        'L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z'
    ]
else:
    CLASS_NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[:NUM_CLASSES]

print(f"🧠 Model classes: {NUM_CLASSES}")

# =========================
# MEDIAPIPE HANDS
# =========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture("http://10.82.105.116:8080/video")

print("🎥 Camera started. Press Q to quit.")

IMG_SIZE = 128

# =========================
# MAIN LOOP
# =========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]

            x1 = max(int(min(xs) * w) - 40, 0)
            y1 = max(int(min(ys) * h) - 40, 0)
            x2 = min(int(max(xs) * w) + 40, w)
            y2 = min(int(max(ys) * h) + 40, h)

            hand_img = frame[y1:y2, x1:x2]
            if hand_img.size == 0:
                continue

            # ===== PREPROCESS =====
            hand_img = cv2.resize(hand_img, (IMG_SIZE, IMG_SIZE))
            hand_img = cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB)
            hand_img = hand_img / 255.0
            hand_img = np.expand_dims(hand_img, axis=0)

            # ===== PREDICT =====
            preds = model.predict(hand_img, verbose=0)[0]
            idx = int(np.argmax(preds))
            conf = float(preds[idx])

            label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else "Unknown"

            # ===== DRAW =====
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(
                frame,
                f"{label} ({int(conf*100)}%)",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,255,255),
                2
            )

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("ASL Live Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
