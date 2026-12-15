### -------------------------------
### -------- Commands -------------
### -------------------------------

#python -m pip uninstall opencv-python -y
#python -m pip install opencv-python==4.10.0.84
#python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'CascadeClassifier'))"

### -------------------------------
### --------- Imports -------------
### -------------------------------

import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

### -------------------------------
### ---------- Config -------------
### -------------------------------

face_cascade = cv.CascadeClassifier('../haar/haarcascade_frontalface_alt.xml')
face_cascade_eyes = cv.CascadeClassifier('../haar/haarcascade_eye_tree_eyeglasses.xml')

deer = cv.imread('../images/deer.png', cv.IMREAD_UNCHANGED)
red_noise = cv.imread('../images/red_noise.png', cv.IMREAD_UNCHANGED)

cap = cv.VideoCapture('../images/video1.mp4')

### -------------------------------
### --------- Traitement ----------
### -------------------------------

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Détecter les visages
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    eyes = face_cascade_eyes.detectMultiScale(gray, 1.1, 4)

    ### -------------------------------
    ### ---------- Visages ------------
    ### -------------------------------

    for (x, y, w, h) in faces:

        deer_w = int(w * 1.8)
        deer_h = int(deer_w * deer.shape[0] / deer.shape[1])
        
        pos_x = x + (w - deer_w) // 2
        pos_y = y - int(h * 0.6)

        pos_x = max(0, pos_x)
        pos_y = max(0, pos_y)

        deer_resized = cv.resize(deer, (deer_w, deer_h))

        if deer_resized.shape[2] == 4:
            alpha = deer_resized[:, :, 3:4] / 255.0
            roi = frame[pos_y:pos_y+deer_h, pos_x:pos_x+deer_w]

            if roi.shape[:2] == deer_resized.shape[:2]:
                roi[:] = (
                    alpha * deer_resized[:, :, :3] +
                    (1 - alpha) * roi
                ).astype(np.uint8)

    ### -------------------------------
    ### ------------ Nez --------------
    ### -------------------------------

    for (x, y, w, h) in faces:

        red_noise_w = int(w * 0.80)
        red_noise_h = int(red_noise_w * red_noise.shape[0] / red_noise.shape[1])

        pos_x = x + (w - red_noise_w) // 2
        pos_y = y + int(h * 0.35)

        pos_x = max(0, pos_x)
        pos_y = max(0, pos_y)

        red_noise_resized = cv.resize(red_noise, (red_noise_w, red_noise_h))

        if red_noise_resized.shape[2] == 4:
            alpha = red_noise_resized[:, :, 3:4] / 255.0
            roi = frame[pos_y:pos_y+red_noise_h, pos_x:pos_x+red_noise_w]

            if roi.shape[:2] == red_noise_resized.shape[:2]:
                roi[:] = (
                    alpha * red_noise_resized[:, :, :3] +
                    (1 - alpha) * roi
                ).astype(np.uint8)

    cv.imshow('Preview', frame)

    if cv.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()