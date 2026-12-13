import cv2
import mediapipe as mp
import joblib
import numpy as np
import win32com.client
from collections import deque, Counter

# ---- TEXT-TO-SPEECH SETUP (single persistent voice, async playback) ----
tts_voice = win32com.client.Dispatch("SAPI.SpVoice")
SVSFlagAsync = 1   # speaks without blocking the program, plays immediately in background

def speak(text):
    tts_voice.Speak(text, SVSFlagAsync)
# -------------------------------

# Load the trained model
model = joblib.load('gesture_model.pkl')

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

def get_landmarks(hand_landmarks):
    data = []
    for landmark in hand_landmarks.landmark:
        data.extend([landmark.x, landmark.y, landmark.z])
    return data

def smooth(new_values, prev_smoothed, alpha=0.5):
    if prev_smoothed is None or len(prev_smoothed) != len(new_values):
        return new_values
    return [alpha * prev + (1 - alpha) * new for prev, new in zip(prev_smoothed, new_values)]

# ---- SETTINGS ----
CONFIDENCE_THRESHOLD = 50.0
HOLD_FRAMES_NEEDED = 2
COOLDOWN_FRAMES = 10
PREDICTION_BUFFER_SIZE = 5
# ------------------

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open camera. Try changing VideoCapture(0) to VideoCapture(1).")
    exit()

print("\n📷 Camera started!")
print("👋 Hold a gesture steady to add it to the sentence")
print("🔊 Each confirmed word will be spoken aloud")
print("➡️  Press 'V' to replay the full sentence")
print("➡️  Press 'C' to CLEAR sentence")
print("➡️  Press 'B' to BACKSPACE (remove last word)")
print("➡️  Press 'Q' to QUIT\n")

sentence = []
current_gesture = None
hold_counter = 0
cooldown_counter = 0
smoothed_landmarks = None
prediction_buffer = deque(maxlen=PREDICTION_BUFFER_SIZE)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction_text = "No hand detected"
    confidence = 0.0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        combined = []
        for hand_landmarks in result.multi_hand_landmarks[:2]:
            combined.extend(get_landmarks(hand_landmarks))
        while len(combined) < 126:
            combined.append(0.0)
        combined = combined[:126]

        combined = smooth(combined, smoothed_landmarks)
        smoothed_landmarks = combined

        features = np.array(combined).reshape(1, -1)
        raw_prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = max(probabilities) * 100

        prediction_buffer.append(raw_prediction)
        prediction = Counter(prediction_buffer).most_common(1)[0][0]
        prediction_text = prediction

        if cooldown_counter > 0:
            cooldown_counter -= 1
        elif confidence >= CONFIDENCE_THRESHOLD:
            if prediction == current_gesture:
                hold_counter += 1
            else:
                current_gesture = prediction
                hold_counter = 1

            if hold_counter == HOLD_FRAMES_NEEDED:
                sentence.append(prediction)
                speak(prediction)
                cooldown_counter = COOLDOWN_FRAMES
                hold_counter = 0
        else:
            current_gesture = None
            hold_counter = 0
    else:
        smoothed_landmarks = None
        prediction_buffer.clear()
        current_gesture = None
        hold_counter = 0

    cv2.putText(frame, f"Gesture: {prediction_text}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence:.1f}%", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    if current_gesture and hold_counter > 0:
        bar_width = int((hold_counter / HOLD_FRAMES_NEEDED) * 200)
        cv2.rectangle(frame, (10, 100), (10 + bar_width, 115), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, 100), (210, 115), (255, 255, 255), 2)

    # ---- Wrapped, multi-line sentence display ----
    frame_height, frame_width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    max_line_width = frame_width - 20

    lines = []
    current_line = ""
    for word in sentence:
        test_line = (current_line + " " + word).strip()
        text_width = cv2.getTextSize(test_line, font, font_scale, thickness)[0][0]
        if text_width > max_line_width and current_line:
            lines.append(current_line)
            current_line = word
        else:
            current_line = test_line
    if current_line:
        lines.append(current_line)

    lines = lines[-3:]  # only show the last 3 lines

    line_height = 30
    box_height = 20 + line_height * max(len(lines), 1)
    cv2.rectangle(frame, (0, frame_height - box_height), (frame_width, frame_height), (0, 0, 0), -1)

    for i, line in enumerate(lines):
        y = frame_height - box_height + 25 + (i * line_height)
        cv2.putText(frame, line, (10, y), font, font_scale, (255, 255, 255), thickness)
    # -------------------------------------------------

    cv2.imshow("Live Gesture Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('c') or key == ord('C'):
        sentence = []
        print("🗑️ Sentence cleared")
    elif key == ord('b') or key == ord('B'):
        if sentence:
            removed = sentence.pop()
            print(f"⬅️ Removed: '{removed}'")
    elif key == ord('v') or key == ord('V'):
        if sentence:
            speak(" ".join(sentence))
            print(f"🔊 Speaking: {' '.join(sentence)}")

cap.release()
cv2.destroyAllWindows()
print(f"\n📝 Final sentence: {' '.join(sentence)}")