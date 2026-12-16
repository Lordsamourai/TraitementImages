### -------------------------------
### -------- Commands -------------
### -------------------------------

#python -m pip uninstall opencv-python -y
#python -m pip install opencv-python==4.10.0.84
#python -m pip install mediapipe

### -------------------------------
### --------- Imports -------------
### -------------------------------

import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
import mediapipe as mp
import time

### -------------------------------
### ---------- Config -------------
### -------------------------------

face_cascade = cv.CascadeClassifier('../haar/haarcascade_frontalface_alt.xml')
face_cascade_eyes = cv.CascadeClassifier('../haar/haarcascade_eye_tree_eyeglasses.xml')

deer = cv.imread('../images/deer.png', cv.IMREAD_UNCHANGED)
red_noise = cv.imread('../images/red_noise.png', cv.IMREAD_UNCHANGED)

# Détection des mains avec MediaPipe Tasks

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="../tasks/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

hands = HandLandmarker.create_from_options(options)

hand_was_raised = False

### -------------------------------
### ---------- Camera -------------
### -------------------------------

# Open the default camera
cam = cv.VideoCapture(0)

cam.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

# Get the default frame width and height
frame_width = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))

# Création de la vidéo
fourcc = cv.VideoWriter_fourcc(*'mp4v')
out = cv.VideoWriter(
    'output.mp4',
    fourcc,
    20.0,
    (frame_width, frame_height)
)

# Création d'une fenêtre redimensionnable
cv.namedWindow('Camera', cv.WINDOW_NORMAL)

# Taille de la fenêtre
cv.resizeWindow('Camera', 1280, 800)

### -------------------------------
### --------- Fonctions -----------
### -------------------------------

def overlay_transparent(frame, overlay, x, y):

    frame_h, frame_w = frame.shape[:2]
    overlay_h, overlay_w = overlay.shape[:2]

    # Calcul de la zone visible dans la caméra
    x1 = max(x, 0)
    y1 = max(y, 0)

    x2 = min(x + overlay_w, frame_w)
    y2 = min(y + overlay_h, frame_h)

    # Rien à afficher si l'image est complètement hors cadre
    if x1 >= x2 or y1 >= y2:
        return

    # Coordonnées correspondantes dans l'image originale
    ox1 = x1 - x
    oy1 = y1 - y

    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    # Découpage de l'image
    overlay_crop = overlay[oy1:oy2, ox1:ox2]

    # Extraction de la transparence
    if overlay_crop.shape[2] == 4:

        alpha = overlay_crop[:, :, 3:4] / 255.0

        overlay_rgb = overlay_crop[:, :, :3]

    else:
        alpha = np.ones((*overlay_crop.shape[:2], 1))
        overlay_rgb = overlay_crop

    # Zone correspondante dans la caméra
    roi = frame[y1:y2, x1:x2]

    # Superposition
    frame[y1:y2, x1:x2] = (
        alpha * overlay_rgb +
        (1 - alpha) * roi
    ).astype(np.uint8)

while True:

    ret, frame = cam.read()

    if not ret:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Détecter les visages
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    eyes = face_cascade_eyes.detectMultiScale(gray, 1.1, 4)

    ### -------------------------------
    ### ----------- Mains -------------
    ### -------------------------------

    # Détection des mains
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms = int(time.monotonic() * 1000)

    results = hands.detect_for_video(mp_image, timestamp_ms)

    hand_raised = False

    if results.hand_landmarks and len(faces) > 0:

        # Position du haut de la tête
        face_y = min(y for (x, y, w, h) in faces)

        for hand in results.hand_landmarks:

            # Position du poignet (landmark 0)
            wrist = hand[0]

            wrist_y = int(wrist.y * frame.shape[0])

            # Main au-dessus de la tête
            if wrist_y < face_y:
                hand_raised = True

    # Détecter le passage de main baissée à main levée
    if hand_raised and not hand_was_raised:
        cv.putText(
                                frame,
                                "MAIN LEVEE !",
                                (30, 50),
                                cv.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 0),
                                2
                            )

    hand_was_raised = hand_raised

    ### -------------------------------
    ### ---------- Visages ------------
    ### -------------------------------

    for (x, y, w, h) in faces:

        deer_w = int(w * 1.8)
        deer_h = int(deer_w * deer.shape[0] / deer.shape[1])

        pos_x = x + (w - deer_w) // 2
        pos_y = y - int(h * 0.8)

        deer_resized = cv.resize(deer, (deer_w, deer_h))

        overlay_transparent(
            frame,
            deer_resized,
            pos_x,
            pos_y
        )

    ### -------------------------------
    ### ------------ Nez --------------
    ### -------------------------------

    for (x, y, w, h) in faces:

        red_noise_w = int(w * 0.80)
        red_noise_h = int(
            red_noise_w * red_noise.shape[0] / red_noise.shape[1]
        )

        pos_x = x + (w - red_noise_w) // 2
        pos_y = y + int(h * 0.35)

        red_noise_resized = cv.resize(
            red_noise,
            (red_noise_w, red_noise_h)
        )

        overlay_transparent(
            frame,
            red_noise_resized,
            pos_x,
            pos_y
        )

    # Write the frame to the output file
    out.write(frame)
    cv.imshow('Camera', frame)

    if cv.waitKey(25) & 0xFF == ord('q'):
        break

hands.close()
cam.release()
out.release()
cv.destroyAllWindows()