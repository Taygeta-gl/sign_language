import cv2
import numpy as np
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Инициализация детектора
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
landmarker = vision.HandLandmarker.create_from_options(options)

# Загрузка модели
try:
    model = joblib.load("sign_model.pkl")
except:
    model = None
    print("Warning: sign_model.pkl not found.")

cap = cv2.VideoCapture(0)
subtitle = ""

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Обработка изображения
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            coords = []
            for lm in hand_landmarks:
                coords.extend([lm.x, lm.y, lm.z])
            
            if model:
                prediction = model.predict([coords])
                subtitle = str(prediction[0])
            else:
                subtitle = "Hand Detected"

            # Рисуем точки
            for lm in hand_landmarks:
                ih, iw, _ = frame.shape
                x, y = int(lm.x * iw), int(lm.y * ih)
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
    else:
        subtitle = ""

    cv2.putText(frame, subtitle, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow("Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
