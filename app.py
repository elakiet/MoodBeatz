from flask import Flask, render_template, Response, request, redirect
import cv2
import numpy as np
import mediapipe as mp
from keras.models import load_model
import os
import webbrowser

app = Flask(__name__)

model_path = "model.h5"
labels_path = "labels.npy"

if not os.path.exists(model_path) or not os.path.exists(labels_path):
    raise FileNotFoundError("❌ Model file (model.h5) or labels file (labels.npy) not found! Train the model first.")

print("🔄 Loading model...")
model = load_model(model_path)
label = np.load(labels_path)

holistic = mp.solutions.holistic
hands = mp.solutions.hands
holis = holistic.Holistic()
drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

detected_emotion = ""


def generate_frames():
    global detected_emotion
    while True:
        lst = []
        success, frm = cap.read()
        if not success:
            break
        else:
            frm = cv2.flip(frm, 1)
            res = holis.process(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))

            if res.face_landmarks:
                for i in res.face_landmarks.landmark:
                    lst.append(i.x - res.face_landmarks.landmark[1].x)
                    lst.append(i.y - res.face_landmarks.landmark[1].y)

                if res.left_hand_landmarks:
                    for i in res.left_hand_landmarks.landmark:
                        lst.append(i.x - res.left_hand_landmarks.landmark[8].x)
                        lst.append(i.y - res.left_hand_landmarks.landmark[8].y)
                else:
                    lst.extend([0.0] * 42)

                if res.right_hand_landmarks:
                    for i in res.right_hand_landmarks.landmark:
                        lst.append(i.x - res.right_hand_landmarks.landmark[8].x)
                        lst.append(i.y - res.right_hand_landmarks.landmark[8].y)
                else:
                    lst.extend([0.0] * 42)

                lst = np.array(lst).reshape(1, -1)

                detected_emotion = label[np.argmax(model.predict(lst))]
                print(f"🎭 Detected Emotion: {detected_emotion}")

                cv2.putText(frm, f"Emotion: {detected_emotion}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            drawing.draw_landmarks(frm, res.face_landmarks, holistic.FACEMESH_CONTOURS)
            drawing.draw_landmarks(frm, res.left_hand_landmarks, hands.HAND_CONNECTIONS)
            drawing.draw_landmarks(frm, res.right_hand_landmarks, hands.HAND_CONNECTIONS)

            ret, buffer = cv2.imencode('.jpg', frm)
            frm = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frm + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/recommend', methods=['POST'])
def recommend():
    global detected_emotion
    lang = request.form['language']
    singer = request.form['singer']

    if not detected_emotion:
        return "❌ Emotion not detected yet. Try again."

    search_query = f"https://www.youtube.com/results?search_query={lang}+{detected_emotion}+song+{singer}"
    webbrowser.open(search_query)

    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)
