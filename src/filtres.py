
from pathlib import Path
import cv2 as cv
import numpy as np
import random

DOSSIER = Path(__file__).parent

VIDEO_PATH = DOSSIER / ".." / "images" / "video1.mp4"
FACE_PATH = DOSSIER / ".." / "haar" / "haarcascade_frontalface_alt.xml"
WOOD_PATH = DOSSIER / ".." / "images" / "wood_deer.png"
NOISE_PATH = DOSSIER / ".." / "images" / "red_noise.png"
DEER_PATH = DOSSIER / ".." / "images" / "deer.png"

# Permet de resize une image selon son ratio et d'éviter un rendu bizzarre
def resize(image, largeur):
    hauteur = int(image.shape[0] * largeur / image.shape[1])
    return cv.resize(image, (largeur, hauteur))

# Afficher une image sur une autre
def afficher_image(frame, image, x, y):
    h, w = image.shape[:2]
    hauteur, largeur = frame.shape[:2]

    x1 = max(x, 0)
    y1 = max(y, 0)
    x2 = min(x + w, largeur)
    y2 = min(y + h, hauteur)

    if x1 >= x2 or y1 >= y2:
        return

    image = image[y1-y:y2-y, x1-x:x2-x]
    zone = frame[y1:y2, x1:x2]

    alpha = image[:, :, 3] / 255.0
    alpha = alpha[:, :, np.newaxis]

    zone[:] = alpha * image[:, :, :3] + (1 - alpha) * zone


# Classe pour les cerfs qui bougent
class Cerf:

    def __init__(self, direction, largeur, hauteur, image):
        self.image = resize(image, 80)
        self.image_normale = self.image.copy()

        self.image_touche = self.image.copy()
        couleur = np.array([200, 150, 50])
        self.image_touche[:, :, :3] = (
            0.4 * self.image[:, :, :3] + 0.6 * couleur
        ).astype(np.uint8)

        self.direction = direction
        self.vitesse = 5
        self.visible = True

        self.h, self.w = self.image.shape[:2]

        if direction == "left_to_right":
            self.x = -self.w
            self.y = random.randint(0, max(0, hauteur - self.h))
        else:
            self.x = random.randint(0, max(0, largeur - self.w))
            self.y = -self.h

    # Déplacer le cerf
    def deplacer(self, largeur, hauteur):

        if self.direction == "left_to_right":
            self.x += self.vitesse

            if self.x > largeur:
                self.visible = False

        else:
            self.y += self.vitesse

            if self.y > hauteur:
                self.visible = False

    # Vérifier si le cerf touche un visage
    def collision(self, x, y, w, h):

        return (
            self.x < x + w and
            self.x + self.w > x and
            self.y < y + h and
            self.y + self.h > y
        )

    # Afficher le cerf
    def afficher(self, frame):
        afficher_image(frame, self.image, int(self.x), int(self.y))


# Classe pour les filtres
class Filtres:

    def __init__(self):

        self.detecteur = cv.CascadeClassifier(str(FACE_PATH))

        if self.detecteur.empty():
            raise FileNotFoundError("Fichier de détection introuvable")

        self.wood = cv.imread(str(WOOD_PATH), cv.IMREAD_UNCHANGED)
        self.noise = cv.imread(str(NOISE_PATH), cv.IMREAD_UNCHANGED)
        self.deer = cv.imread(str(DEER_PATH), cv.IMREAD_UNCHANGED)

        self.wood_actif = False
        self.noise_actif = False

        self.cerfs = []

    # Ajouter un cerf
    def ajouter_cerf(self, direction, largeur, hauteur):
        cerf = Cerf(direction, largeur, hauteur, self.deer)
        self.cerfs.append(cerf)

    # Activer ou désactiver un filtre
    def basculer(self, nom):
        if nom == "wood":
            self.wood_actif = not self.wood_actif
            return self.wood_actif
        if nom == "noise":
            self.noise_actif = not self.noise_actif
            return self.noise_actif

    # Enlever tous les filtres et les cerfs
    def tout_retirer(self):
        self.wood_actif = False
        self.noise_actif = False
        self.cerfs.clear()

    # Appliquer les filtres sur l'image
    def appliquer(self, frame):

        hauteur, largeur = frame.shape[:2]

        gris = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        visages = self.detecteur.detectMultiScale(gris, 1.1, 5)

        # Déplacer et afficher les cerfs
        for cerf in self.cerfs:

            cerf.deplacer(largeur, hauteur)

            touche = False

            for (x, y, w, h) in visages:
                if cerf.collision(x, y, w, h):
                    touche = True

            if touche:
                cerf.image = cerf.image_touche
            else:
                cerf.image = cerf.image_normale

            cerf.afficher(frame)

        # Supprimer les cerfs qui sont sortis de l'écran
        self.cerfs = [cerf for cerf in self.cerfs if cerf.visible]

        # Appliquer les filtres sur les visages
        for (x, y, w, h) in visages:

            if self.wood_actif and self.wood is not None:
                image = resize(self.wood, int(w * 1.6))
                afficher_image(
                    frame, image,
                    x + (w - image.shape[1]) // 2,
                    y - h // 2
                )

            if self.noise_actif and self.noise is not None:
                image = resize(self.noise, int(w * 0.8))
                afficher_image(
                    frame, image,
                    x + (w - image.shape[1]) // 2,
                    y + h // 4
                )

        return frame
