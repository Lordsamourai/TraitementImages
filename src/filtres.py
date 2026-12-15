from pathlib import Path
from random import random

import cv2 as cv
import numpy as np
import random

PROJET_FOLDER = Path(__file__).parent
VIDEO_PATH = PROJET_FOLDER / ".." / "images" / "video1.mp4"
FACE_PATH = PROJET_FOLDER / ".." / "haar" / "haarcascade_frontalface_alt.xml"
WOOD_PATH = PROJET_FOLDER / ".." / "images" / "wood_deer.png"
NOISE_PATH = PROJET_FOLDER / ".." / "images" / "red_noise.png"
DEER_PATH = PROJET_FOLDER / ".." / "images" / "deer.png"

def load_image(chemin):
    img = cv.imread(str(chemin), cv.IMREAD_UNCHANGED)
    return img

def show_frame(frame, overlay, x, y):
    h, w = overlay.shape[:2]
    fh, fw = frame.shape[:2]

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, fw), min(y + h, fh)
    if x1 >= x2 or y1 >= y2:
        return

    ov = overlay[y1 - y:y2 - y, x1 - x:x2 - x]
    roi = frame[y1:y2, x1:x2]
    alpha = ov[:, :, 3:4] / 255.0
    roi[:] = (alpha * ov[:, :, :3] + (1 - alpha) * roi).astype(np.uint8)

def resize(img, largeur):
    hauteur = int(largeur * img.shape[0] / img.shape[1])
    return cv.resize(img, (largeur, hauteur))

def teinter(img, couleur_bgr, force=0.6):
    teinte = img.copy()
    couleur = np.array(couleur_bgr, dtype=np.float32)
    teinte[:, :, :3] = ((1 - force) * img[:, :, :3] + force * couleur).astype(np.uint8)
    return teinte

class ObjetMobile:
    def __init__(self, direction, largeur, hauteur, image, largeur_objet=80, vitesse=5):
        self.direction = direction
        self.vitesse = vitesse
        self.visible = True

        # On redimensionne UNE fois ici, pas à chaque image
        self.image_normale = resize(image, largeur_objet)
        self.image_touche = teinter(self.image_normale, (200, 150, 50))
        self.image = self.image_normale
        self.h, self.w = self.image.shape[:2]

        if direction == "left_to_right":
            self.x = -self.w 
            self.y = random.randint(0, max(0, hauteur - self.h))  
        else:
            self.x = random.randint(0, max(0, largeur - self.w))
            self.y = -self.h      

    def collision(self, x, y, w, h):
        return (self.x < x + w and self.x + self.w > x and
                self.y < y + h and self.y + self.h > y)

    def move(self, largeur, hauteur):
        if self.direction == "left_to_right":
            self.x += self.vitesse
            if self.x > largeur:
                self.visible = False
        else:
            self.y += self.vitesse
            if self.y > hauteur:
                self.visible = False

    def dessiner(self, frame):
        show_frame(frame, self.image, int(self.x), int(self.y))

class Filtres:
    def __init__(self):
        self.detecteur = cv.CascadeClassifier(str(FACE_PATH))
        if self.detecteur.empty():
            raise FileNotFoundError(f"Haar introuvable : {FACE_PATH}")

        self.images = {
            "wood": load_image(WOOD_PATH),
            "noise": load_image(NOISE_PATH),
            "deer": load_image(DEER_PATH)
        }
        self.actifs = {"wood": False, "noise": False}
        self.objets = [] 

    def ajouter_objet(self, direction, largeur, hauteur):
        image = self.images["deer"]
        self.objets.append(ObjetMobile(direction, largeur, hauteur, image))

    def basculer(self, nom):
        self.actifs[nom] = not self.actifs[nom]
        return self.actifs[nom]

    def tout_retirer(self):
        for nom in self.actifs:
            self.actifs[nom] = False
        self.objets.clear()  

    # --- Application sur une image ---
    def appliquer(self, frame):

        hauteur, largeur = frame.shape[:2]

        gris = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        visages = self.detecteur.detectMultiScale(gris, 1.1, 5)

        for objet in self.objets:
            objet.move(largeur, hauteur)
            if any(objet.collision(x, y, w, h) for (x, y, w, h) in visages):
                objet.image = objet.image_touche
            else:
                objet.image = objet.image_normale
            objet.dessiner(frame)

        self.objets = [o for o in self.objets if o.visible]

        for (x, y, w, h) in visages:
            if self.actifs["wood"] and self.images["wood"] is not None:
                self.filter_deer_wood(frame, x, y, w, h)
            if self.actifs["noise"] and self.images["noise"] is not None:
                self.filter_red_noise(frame, x, y, w, h)

        return frame

    def filter_deer_wood(self, frame, x, y, w, h):
        img = resize(self.images["wood"], int(w * 1.6))
        show_frame(frame, img, x + (w - img.shape[1]) // 2, y - int(h / 2))

    def filter_red_noise(self, frame, x, y, w, h):
        img = resize(self.images["noise"], int(w * 0.80))
        show_frame(frame, img, x + (w - img.shape[1]) // 2, y + int(h / 4))

