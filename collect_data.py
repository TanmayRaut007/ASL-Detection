import cv2
import mediapipe as mp
import os
import time

# =========================
# CONFIG
# =========================
DATASET_DIR = "dataset"
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")   # change later to full A-Z
IMG_SIZE = 224            # image size to save
SAVE_DELAY = 0.08          # seconds between saves

# =========================
# MEDIAPIPE
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

# =========================
# CREATE DATASET FOLDERS
# =========================
os.makedirs(DATASET_DIR, exist_ok=True)
for cls in CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture("http://10.82.105.116:8080/video")

assert cap.isOpened(), "❌ Camera not found"

print("🎥 Camera Ready")
print("Hold keys: ", ", ".join(CLASSES))
print("Press Q to quit")

last_save = time.time()

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        # ---- Bounding Box ----
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]

        x1 = max(int(min(xs) * w) - 50, 0)
        y1 = max(int(min(ys) * h) - 50, 0)
        x2 = min(int(max(xs) * w) + 50, w)
        y2 = min(int(max(ys) * h) + 50, h)

        hand_img = frame[y1:y2, x1:x2]

        if hand_img.size > 0:
            hand_img = cv2.resize(hand_img, (IMG_SIZE, IMG_SIZE))

            # ---- Key Press ----
            key = cv2.waitKey(1) & 0xFF
            for cls in CLASSES:
                if key == ord(cls.lower()) and time.time() - last_save > SAVE_DELAY:
                    folder = os.path.join(DATASET_DIR, cls)
                    count = len(os.listdir(folder))
                    filename = f"{cls}_{count+1:04d}.jpg"
                    path = os.path.join(folder, filename)

                    cv2.imwrite(path, hand_img)
                    last_save = time.time()

                    print(f"💾 Saved: {path}")

                    cv2.putText(
                        frame,
                        f"SAVING {cls}",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 255, 0),
                        3
                    )

        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    cv2.imshow("ASL Image Collector", frame)

    if cv2.waitKey(1) & 0xFF == ord('d'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
