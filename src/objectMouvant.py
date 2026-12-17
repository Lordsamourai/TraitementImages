# -----------------------------------------------------
# --------------------- IMPORT ------------------------
# -----------------------------------------------------

import cv2 as cv
import numpy as np
import random

# -----------------------------------------------------
# --------------------- UTILS -------------------------
# -----------------------------------------------------

# Fonction pour redimensionner une image en gardant le ratio et éviter les rendus bizarres
def resize(image, largeur):
    hauteur = int(image.shape[0] * largeur / image.shape[1])
    return cv.resize(image, (largeur, hauteur))

# Fonction pour superposer une image avec transparence sur une autre
def overlay_transparent(frame, overlay, x, y):

    frame_h, frame_w = frame.shape[:2]
    overlay_h, overlay_w = overlay.shape[:2]

    # Calcul de la zone visible
    x1 = max(x, 0)
    y1 = max(y, 0)

    x2 = min(x + overlay_w, frame_w)
    y2 = min(y + overlay_h, frame_h)

    if x1 >= x2 or y1 >= y2:
        return

    # Coordonnées dans l'image originale
    ox1 = x1 - x
    oy1 = y1 - y

    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    overlay_crop = overlay[oy1:oy2, ox1:ox2]

    # Gestion de la transparence
    if overlay_crop.shape[2] == 4:
        alpha = overlay_crop[:, :, 3:4] / 255.0
        overlay_rgb = overlay_crop[:, :, :3]
    else:
        alpha = np.ones((*overlay_crop.shape[:2], 1))
        overlay_rgb = overlay_crop

    roi = frame[y1:y2, x1:x2]

    frame[y1:y2, x1:x2] = (
        alpha * overlay_rgb +
        (1 - alpha) * roi
    ).astype(np.uint8)

# -----------------------------------------------------
# -------------------- OBJECTS ------------------------
# -----------------------------------------------------

# Classe qui gère les objets en mouvement
class ObjectMouvant:
    def __init__(self, direction, largeur, hauteur, image):
        self.image = resize(image, 80)
        self.image_normale = self.image.copy()

        # Image affichée lors d'une collision
        self.image_touche = self.image.copy()

        couleur = np.array([200, 150, 50])

        self.image_touche[:, :, :3] = (
            0.4 * self.image[:, :, :3] + 0.6 * couleur
        ).astype(np.uint8)

        # Paramètres de l'object
        self.direction = direction
        self.vitesse = 5
        self.visible = True

        self.h, self.w = self.image.shape[:2]

        # Permet de savoir d'ou vas sortir l'object
        if direction == "horizontal":
            self.x = -self.w
            self.y = random.randint(0, max(0, hauteur - self.h))
        else:
            self.x = random.randint(0, max(0, largeur - self.w))
            self.y = -self.h

    # Fonction pour déplacer l'object
    def move(self, largeur, hauteur):
        if self.direction == "horizontal":
            self.x += self.vitesse
            if self.x > largeur:
                self.visible = False
        else:
            self.y += self.vitesse
            if self.y > hauteur:
                self.visible = False

    # Fonction pour vérifier si l'object rentre en collision avec un visage ou une main
    def collision(self, x, y, w, h):
        return (
            self.x < x + w and
            self.x + self.w > x and
            self.y < y + h and
            self.y + self.h > y
        )

    # Fonction pour afficher l'object sur le frame
    def show(self, frame):
        overlay_transparent(
            frame,
            self.image,
            int(self.x),
            int(self.y)
        )