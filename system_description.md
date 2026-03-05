# Sign Language Recognition System: Component Breakdown

## 1. Camera Input
- Uses OpenCV (`cv2.VideoCapture(0)`) to access your webcam and capture live video frames.
- Each frame is processed in real-time for hand detection and recognition.

## 2. Hand Detection & Tracking
- Utilizes MediaPipe Hands (`mp.solutions.hands`) to detect and track up to two hands per frame.
- MediaPipe provides 21 hand landmarks (x, y, z coordinates) for each detected hand.
- Landmarks are drawn on the video for visualization.

## 3. Sign Recognition
- The system includes a placeholder class (`DummySignRecognizer`) for sign prediction.
- In a real system, you would replace this with a trained machine learning model (e.g., TensorFlow, PyTorch, scikit-learn) that takes hand landmarks as input and outputs the recognized sign.
- The model should be trained on a labeled dataset of sign language gestures (e.g., ASL Alphabet dataset).

## 4. Subtitle Display
- Recognized sign words/phrases are displayed as subtitles on the video using OpenCV's `cv2.putText()`.
- Subtitles update live as new signs are detected.

## 5. Main Loop
- Continuously captures frames, detects hands, predicts signs, and displays subtitles until you press 'q' to quit.

---

# How to Train and Integrate a Real Sign Recognition Model

1. **Collect Data:**
   - Use a public dataset (e.g., ASL Alphabet) or record your own hand gesture videos.
   - Extract hand landmarks from each frame using MediaPipe.
   - Label each set of landmarks with the corresponding sign.

2. **Train Model:**
   - Use a machine learning framework (TensorFlow, PyTorch, scikit-learn).
   - Train a classifier (e.g., neural network, SVM) to map landmarks to sign labels.
   - Save the trained model (e.g., as a `.h5` or `.pt` file).

3. **Integrate Model:**
   - Load the trained model in `main.py`.
   - Replace `DummySignRecognizer` with your model's prediction logic.
   - Use the model to predict signs from live hand landmarks.

---

# How to Run and Customize the System

1. **Install Dependencies:**
   - Run `pip install -r requirements.txt`.

2. **Start the System:**
   - Run `python src/main.py`.
   - The webcam window will open and display live subtitles for detected signs.

3. **Customize:**
   - To recognize real signs, train and integrate your own model as described above.
   - Adjust subtitle display, add support for phrases, or improve UI as needed.

---

# Summary
This system provides a foundation for real-time sign language recognition using computer vision and machine learning. You can extend it by training a real sign recognition model and customizing the UI for your needs.

Created by GitHub Copilot (GPT-4.1)
