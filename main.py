import cv2
import numpy as np
import joblib
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core import Image

mp_image = Image(image_format=Image.ImageFormat.SRGB, data=frame_rgb)
result = landmarker.detect_for_video(mp_image, timestamp_ms=timestamp_ms)

# Initialize HandLandmarker
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2
)
landmarker = HandLandmarker.create_from_options(options)

# Load trained model (or fallback dummy)
try:
    model = joblib.load("sign_model.pkl")
except:
    model = None
    print("No trained model found. Using dummy recognizer.")

class SignRecognizer:
    def predict(self, landmarks):
        if model:
            return model.predict([landmarks])[0]
        else:
            return "Hello"

sign_recognizer = SignRecognizer()

cap = cv2.VideoCapture(0)
subtitle = ''

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
    result = landmarker.detect_for_video(frame_rgb, timestamp_ms=timestamp_ms)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            landmarks = []
            for lm in hand.landmarks:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(landmarks).flatten()
            subtitle = sign_recognizer.predict(landmarks)

            # Draw skeleton
            for connection in hand.connections:
                start = connection.start
                end = connection.end
                x1, y1 = int(hand.landmarks[start].x * frame.shape[1]), int(hand.landmarks[start].y * frame.shape[0])
                x2, y2 = int(hand.landmarks[end].x * frame.shape[1]), int(hand.landmarks[end].y * frame.shape[0])
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    else:
        subtitle = ''

    cv2.putText(frame, subtitle, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()