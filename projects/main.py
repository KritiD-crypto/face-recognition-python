import cv2
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
import sys
import json
import os
import mediapipe as mp
from datetime import datetime
from PySide6.QtWidgets import QApplication, QWidget, QLineEdit, QPushButton, QVBoxLayout, QHBoxLayout, QLabel

# ---------------- APP ----------------
app = QApplication(sys.argv)
window = QWidget()
window.setWindowTitle("Face Recognition System")

screen = app.primaryScreen().availableGeometry()
window.resize(int(screen.width() * 0.7), int(screen.height() * 0.7))

layout = QVBoxLayout(window)

# ---------------- NAVBAR ----------------
navbar = QWidget()
navbar.setFixedHeight(60)
layout.addWidget(navbar)

navbar_layout = QHBoxLayout(navbar)
navbar.setObjectName("navbar")

title = QLabel("Face Recognition System")
title.setAlignment(Qt.AlignCenter)
navbar_layout.addWidget(title)

# ---------------- CONTENT ----------------
content = QWidget()
layout.addWidget(content)

content_layout = QVBoxLayout(content)
content.setObjectName("content")

camera = QLabel("Camera feed here")
camera.setMinimumHeight(300)
camera.setAlignment(Qt.AlignCenter)
content_layout.addWidget(camera)

name_input = QLineEdit()
name_input.setPlaceholderText("Enter person name (for registration)")
name_input.setFixedWidth(300)
content_layout.addWidget(name_input, alignment=Qt.AlignCenter)

enroll_btn = QPushButton("Register Face")
enroll_btn.setFixedWidth(300)
content_layout.addWidget(enroll_btn, alignment=Qt.AlignCenter)

status_label = QLabel("")
status_label.setAlignment(Qt.AlignCenter)
content_layout.addWidget(status_label)

# ---------------- STYLE ----------------
window.setStyleSheet("""
QWidget {
    color: white;
    font-family: Arial;
}

QWidget#navbar {
    background-color: #1f1f1f;
}

QWidget#content {
    background-color: #181818;
}

QLabel {
    font-size: 20px;
    font-weight: bold;
}

QLineEdit {
    background-color: #222222;
    border: 2px solid #333333;
    border-radius: 8px;
    padding: 8px;
}

QLineEdit:focus {
    border: 2px solid #4da3ff;
}

QPushButton {
    background-color: #2d2d2d;
    border: 2px solid #444444;
    border-radius: 10px;
    padding: 10px;
    font-weight: bold;
}

QPushButton:hover {
    border: 2px solid #4da3ff;
}

QPushButton:pressed {
    background-color: #4da3ff;
    color: black;
}
""")

# ---------------- DATA ----------------
if os.path.exists("face_encodings.json"):
    with open("face_encodings.json", "r") as f:
        known_faces = json.load(f)
else:
    known_faces = {}

def log_visitor(name):
    now = datetime.now()
    with open("visitor_log.csv", "a") as f:
        f.write(f"{name},{now.date()},{now.strftime('%H:%M:%S')}\n")

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5
)

current_frame = None
mode = "recognize"
last_logged_name = ""

# ---------------- REGISTER FUNCTION ----------------
def enroll_face():
    global known_faces, mode
    mode = "enroll"

    if current_frame is None:
        status_label.setText("Camera not ready")
        return

    name = name_input.text().strip()
    if name == "":
        status_label.setText("Enter a name")
        return

    rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        status_label.setText("No face detected")
        return

    h, w, _ = current_frame.shape
    enc = []

    for lm in result.multi_face_landmarks[0].landmark:
        enc.extend([int(lm.x * w), int(lm.y * h)])

    xs, ys = enc[0::2], enc[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    fw, fh = max_x - min_x, max_y - min_y
    if fw == 0 or fh == 0:
        status_label.setText("Invalid face")
        return

    norm = []
    for i in range(0, len(enc), 2):
        norm.append((enc[i] - min_x) / fw)
        norm.append((enc[i+1] - min_y) / fh)

    known_faces[name] = norm

    with open("face_encodings.json", "w") as f:
        json.dump(known_faces, f, indent=4)

    status_label.setText(f"{name} registered successfully")
    mode = "recognize"

enroll_btn.clicked.connect(enroll_face)

# ---------------- CAMERA LOOP ----------------
def update_frame():
    global current_frame, last_logged_name

    success, frame = cap.read()
    if not success:
        return

    current_frame = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    name = "Unknown"
    color = (0, 0, 255)

    if result.multi_face_landmarks:
        h, w, _ = frame.shape
        enc = []

        for lm in result.multi_face_landmarks[0].landmark:
            enc.extend([int(lm.x * w), int(lm.y * h)])

        xs, ys = enc[0::2], enc[1::2]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        fw, fh = max_x - min_x, max_y - min_y
        if fw > 0 and fh > 0:
            norm = []
            for i in range(0, len(enc), 2):
                norm.append((enc[i] - min_x) / fw)
                norm.append((enc[i+1] - min_y) / fh)

            best_dist = float("inf")
            for saved_name, saved_enc in known_faces.items():
                dist = sum((norm[i] - saved_enc[i]) ** 2 for i in range(936))
                if dist < best_dist:
                    best_dist = dist
                    name = saved_name

            if best_dist < 0.5:
                color = (0, 255, 0)
                if name != last_logged_name:
                    log_visitor(name)
                    last_logged_name = name

        cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), color, 2)
        cv2.putText(frame, name, (min_x, min_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    status_label.setText(name)

    qimg = QImage(frame.data, frame.shape[1], frame.shape[0],
                   frame.shape[1] * 3, QImage.Format_BGR888)

    camera.setPixmap(QPixmap.fromImage(qimg).scaled(
        camera.width(), camera.height(), Qt.KeepAspectRatio))

# ---------------- TIMER ----------------
timer = QTimer()
timer.timeout.connect(update_frame)
timer.start(30)

# ---------------- RUN ----------------
window.show()
sys.exit(app.exec())























