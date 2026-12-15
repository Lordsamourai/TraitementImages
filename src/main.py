#A face detection
#python -m pip uninstall opencv-python -y
#python -m pip install opencv-python==4.10.0.84
#python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'CascadeClassifier'))"

import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
import tkinter as tk

root = tk.Tk()
root.title("Menu Tkinter")
root.geometry("640x480")
root.minsize(320, 240)

tk.Label(root, text="Tout ceci est un test").pack(padx=20, pady=20)

# Barre de menus
menu_bar = tk.Menu(root)
root.config(menu=menu_bar)

# Menu "Fichier"
file_menu = tk.Menu(menu_bar, tearoff=0)
menu_bar.add_cascade(label="Fichier", menu=file_menu)

file_menu.add_command(label="Nouveau")
file_menu.add_command(label="Ouvrir", command=root.quit)

root.mainloop()

#############################################################################

face_cascade = cv.CascadeClassifier('../haar/haarcascade_frontalface_alt.xml')
face_cascade_eyes = cv.CascadeClassifier('../haar/haarcascade_eye_tree_eyeglasses.xml')

deer = cv.imread('../images/deer.png', cv.IMREAD_UNCHANGED)
red_noise = cv.imread('../images/red_noise.png', cv.IMREAD_UNCHANGED)

cap = cv.VideoCapture('../images/video1.mp4')

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Détecter les visages
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    eyes = face_cascade_eyes.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        center = (x + w//2, y + h//2)
        radius = int(max(w, h) / 2)
        # cv.circle(frame, center, radius, (0, 0, 255), 4)

        deer_w = int(w * 1.6)
        deer_h = int(deer_w * deer.shape[0] / deer.shape[1])

        # Permet de resize
        deer = cv.resize(deer, (deer_w, deer_h))

        pos_x = x + (w - deer_w) // 2
        pos_y = y - int(h / 2)

        roi = frame[pos_y:pos_y+deer_h, pos_x:pos_x+deer_w]

            # Appliquer la transparence
        alpha = deer[:, :, 3] / 255.0

        for c in range(3):
            roi[:, :, c] = (
                alpha * deer[:, :, c] +
                (1 - alpha) * roi[:, :, c]
            ).astype(np.uint8)

    for (x, y, w, h) in faces:

        # On prend les valeurs de x et y 
        red_noise_w = int(w * 0.80)
        red_noise_h = int(red_noise_w * red_noise.shape[0] / red_noise.shape[1])

        # Permet de resize
        red_noise = cv.resize(red_noise, (red_noise_w, red_noise_h))

        pos_x = x + (w - red_noise_w) // 2
        pos_y = y + int(h / 4)

        if (pos_x >= 0 and pos_y >= 0 and
            pos_x + red_noise_w <= frame.shape[1] and
            pos_y + red_noise_h <= frame.shape[0]):

            roi = frame[pos_y:pos_y+red_noise_h, pos_x:pos_x+red_noise_w]

            # Appliquer la transparence
            alpha = red_noise[:, :, 3] / 255.0

            for c in range(3):
                roi[:, :, c] = (
                    alpha * red_noise[:, :, c] +
                    (1 - alpha) * roi[:, :, c]
                ).astype(np.uint8)

    cv.imshow('Red Noise', frame)

    if cv.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()