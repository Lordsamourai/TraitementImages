#A face detection
#python -m pip uninstall opencv-python -y
#python -m pip install opencv-python==4.10.0.84
#python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'CascadeClassifier'))"

import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

# Exercice 1

# face_cascade = cv.CascadeClassifier('./haar/haarcascade_frontalface_alt.xml')
# img = cv.imread('./images/multiple.jpg')

# # Convert into grayscale
# gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
# # Detect faces
# faces = face_cascade.detectMultiScale(gray, 1.1, 4)

# for i in range(len(faces)):
#     img = cv.ellipse(
#         img,
#         (faces[i, 0] + int(faces[i, 2] * 0.5),
#          faces[i, 1] + int(faces[i, 3] * 0.5)),
#         (int(faces[i, 2] * 0.5), int(faces[i, 3] * 0.5)),
#         0, 0, 360, (255, 0, 255), 4
#     )


# #Show RGB image
# rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
# plt.imshow(rgb)
# plt.title('Detected face')
# plt.show()

# Exercice 2

# face_cascade = cv.CascadeClassifier('./haar/haarcascade_frontalface_alt.xml')
# face_cascade_eyes = cv.CascadeClassifier('./haar/haarcascade_eye_tree_eyeglasses.xml')

# cap1 = cv.VideoCapture('./images/video1.mp4')
# cap2 = cv.VideoCapture('./images/video2.mp4')

# while cap2.isOpened():

#     #Cela permet de lire la vidéo
#     ret, frame = cap2.read()

#     #Cela permet de lire la moitié de la vidéo
#     # p1 = frame[0:frame.shape[0],delta:frame.shape[1]];

#     if not ret:
#         break

#     gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

#     faces = face_cascade.detectMultiScale(gray, 1.1, 2)
#     eyes = face_cascade_eyes.detectMultiScale(gray, 1.1, 10)

#     for (x, y, w, h) in faces:
#         center = (x + w//2, y + h//2)
#         radius = int(max(w, h) / 2)
#         cv.circle(frame, center, radius, (0, 0, 255), 4)

#     for (x, y, w, h) in eyes:
#         center = (x + w//2, y + h//2)
#         radius = int(max(w, h) / 2)
#         cv.circle(frame, center, radius, (255, 0, 0), 4)

#     cv.imshow('Face detection', frame)

#     if cv.waitKey(1) & 0xFF == ord('q'):
#         break

# cap2.release()
# cv.destroyAllWindows()

# Exercice 3

face_cascade = cv.CascadeClassifier('./haar/haarcascade_frontalface_alt.xml')
face_cascade_eyes = cv.CascadeClassifier('./haar/haarcascade_eye_tree_eyeglasses.xml')

#sunglasses = cv.imread('./images/sunglasses.png')
#Permet de lire la transparence
sunglasses = cv.imread('./images/sunglasses.png', cv.IMREAD_UNCHANGED)

cap = cv.VideoCapture('./images/video1.mp4')

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Détecter les visages
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:

        # On prend les valeurs de x et y 
        glasses_w = int(w * 0.75)
        glasses_h = int(glasses_w * sunglasses.shape[0] / sunglasses.shape[1])

        # Permet de resize
        glasses = cv.resize(sunglasses, (glasses_w, glasses_h))

        # Positionner les lunettes sur le visage
        pos_x = x + (w - glasses_w) // 2
        pos_y = y + int(h / 4)

        # Vérifier que les lunettes restent dans l'image
        if (pos_x >= 0 and pos_y >= 0 and
            pos_x + glasses_w <= frame.shape[1] and
            pos_y + glasses_h <= frame.shape[0]):

            roi = frame[pos_y:pos_y+glasses_h, pos_x:pos_x+glasses_w]

            # Appliquer la transparence
            alpha = glasses[:, :, 3] / 255.0

            for c in range(3):
                roi[:, :, c] = (
                    alpha * glasses[:, :, c] +
                    (1 - alpha) * roi[:, :, c]
                ).astype(np.uint8)

    cv.imshow('Sunglasses', frame)

    if cv.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()