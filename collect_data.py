import cv2
import mediapipe as mp
import pandas as pd
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.8,
    model_complexity=1
)
mp_draw = mp.solutions.drawing_utils

# ---- SETTINGS ----
GESTURE_NAME = "and"   # Change this for each gesture
SAMPLES_NEEDED = 100
SAVE_PATH = "dataset.csv"
SMOOTHING_FACTOR = 0.5     # 0 = no smoothing, closer to 1 = smoother but slower to react
# ------------------

smoothed_landmarks = None

def get_landmarks(hand_landmarks):
    data = []
    for landmark in hand_landmarks.landmark:
        data.extend([landmark.x, landmark.y, landmark.z])
    return data  # 63 values per hand

def smooth(new_values, prev_smoothed, alpha=SMOOTHING_FACTOR):
    if prev_smoothed is None or len(prev_smoothed) != len(new_values):
        return new_values
    return [alpha * prev + (1 - alpha) * new for prev, new in zip(prev_smoothed, new_values)]

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not open camera. Try changing VideoCapture(0) to VideoCapture(1).")
    exit()

collected = 0
collecting = False
all_data = []

print(f"\n📷 Camera started!")
print(f"👋 Gesture to collect: '{GESTURE_NAME}'")
print(f"➡️  Press 'S' to START collecting")
print(f"➡️  Press 'Q' to QUIT\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        combined = []
        for hand_landmarks in result.multi_hand_landmarks[:2]:
            combined.extend(get_landmarks(hand_landmarks))

        while len(combined) < 126:
            combined.append(0.0)
        combined = combined[:126]

        # Apply smoothing
        combined = smooth(combined, smoothed_landmarks)
        smoothed_landmarks = combined

        if collecting and collected < SAMPLES_NEEDED:
            row = combined + [GESTURE_NAME]
            all_data.append(row)
            collected += 1
    else:
        smoothed_landmarks = None  # reset smoothing when hand disappears

    # Display info on screen
    status = "COLLECTING..." if collecting else "Press S to Start"
    color = (0, 255, 0) if collecting else (0, 0, 255)
    num_hands = len(result.multi_hand_landmarks) if result.multi_hand_landmarks else 0
    cv2.putText(frame, f"Gesture: {GESTURE_NAME}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"Collected: {collected}/{SAMPLES_NEEDED}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Hands detected: {num_hands}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, status, (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s') or key == ord('S'):
        collecting = True
        print(f"✅ Started collecting '{GESTURE_NAME}'...")
    if key == ord('q') or key == ord('Q'):
        break

    if collected >= SAMPLES_NEEDED:
        print(f"✅ Done! Collected {collected} samples for '{GESTURE_NAME}'")
        break

cap.release()
cv2.destroyAllWindows()

if all_data:
    df = pd.DataFrame(all_data)
    file_exists = os.path.exists(SAVE_PATH) and os.path.getsize(SAVE_PATH) > 0
    df.to_csv(SAVE_PATH, mode='a', header=not file_exists, index=False)
    print(f"💾 Saved {len(all_data)} samples to {SAVE_PATH}")
else:
    print("⚠️ No data collected!")