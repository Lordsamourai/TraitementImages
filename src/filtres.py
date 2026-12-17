# -----------------------------------------------------
# --------------------- IMPORT ------------------------
# -----------------------------------------------------

from pathlib import Path
import cv2 as cv
import mediapipe as mp
import time

from objectMouvant import ObjectMouvant, overlay_transparent

# -----------------------------------------------------
# --------------------- CONFIG ------------------------
# -----------------------------------------------------

#Ici on définit les chemins vers les fichiers nécessaires pour trouver les images et haarcascade
DOSSIER = Path(__file__).parent
FACE_PATH = DOSSIER / ".." / "haar" / "haarcascade_frontalface_alt.xml"
WOOD_PATH = DOSSIER / ".." / "images" / "wood_deer.png"
NOSE_PATH = DOSSIER / ".." / "images" / "red_nose.png"
DEER_PATH = DOSSIER / ".." / "images" / "deer.png"

# -----------------------------------------------------
# --------------------- FILTRES -----------------------
# -----------------------------------------------------

# Classe pour les filtres
class Filtres:
    def __init__(self):
        self.detecteur = cv.CascadeClassifier(str(FACE_PATH))

        # On récupère les images à appliquer sur le visage
        self.wood = cv.imread(str(WOOD_PATH), cv.IMREAD_UNCHANGED)
        self.nose = cv.imread(str(NOSE_PATH), cv.IMREAD_UNCHANGED)
        self.deer = cv.imread(str(DEER_PATH), cv.IMREAD_UNCHANGED)

        self.wood_actif = False
        self.nose_actif = False
        self.crayon_actif = False

        # Liste des images en mouvement
        self.objects = []
        self.mains = []

        # -------------------------------
        # Détection des mains
        # -------------------------------
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(
                    DOSSIER / ".." / "tasks" / "hand_landmarker.task"
                )
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2
        )

        self.hands = mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )

        self.hand_was_raised = False
        self.timestamp_ms = 0

    # Fonction qui permet d'ajouter un objet en mouvement
    def add_object(self, direction, largeur, hauteur):
        image = ObjectMouvant(
            direction,
            largeur,
            hauteur,
            self.deer
        )

        self.objects.append(image)

    # Fonction qui permet d'enlever tous les filtres et les objets en mouvement
    def remove_all(self):
        self.wood_actif = False
        self.nose_actif = False
        self.crayon_actif = False
        self.objects.clear()

    # Détecter si une main est levée
    def manage_hands(self, frame, visages):
        # On vide la liste des mains détectées
        self.mains = []

        hauteur = frame.shape[0]

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        self.timestamp_ms = max(
            self.timestamp_ms + 1,
            int(time.monotonic() * 1000)
        )

        results = self.hands.detect_for_video(
            mp_image,
            self.timestamp_ms
        )

        hand_raised = False

        if results.hand_landmarks and len(visages) > 0:
            # Position du haut de la tête
            face_y = min(y for (x, y, w, h) in visages)

            for hand in results.hand_landmarks:
                # Position du poignet
                wrist = hand[0]

                wrist_y = int(wrist.y * hauteur)

                points_x = [int(point.x * frame.shape[1]) for point in hand]
                points_y = [int(point.y * hauteur) for point in hand]

                x_min = min(points_x)
                x_max = max(points_x)
                y_min = min(points_y)
                y_max = max(points_y)

                self.mains.append((
                    x_min,
                    y_min,
                    x_max - x_min,
                    y_max - y_min
                ))

                if wrist_y < face_y:
                    hand_raised = True
                    break

        # Détecter le passage de main baissée à main levée
        if hand_raised and not self.hand_was_raised:
            cv.putText(
                frame,
                "MAIN LEVEE !",
                (30, 50),
                cv.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            hauteur, largeur = frame.shape[:2]

            # On ajoute un objet quand la main est levée
            self.add_object(
                "left_to_right",
                largeur,
                hauteur
            )

        self.hand_was_raised = hand_raised

    # Fonction qui permet de gérer les objets en mouvement
    def manage_objects(self, frame, visages):
        hauteur, largeur = frame.shape[:2]

        for image in self.objects:
            image.move(largeur, hauteur)
            hit = False

            for (x, y, w, h) in visages:
                if image.collision(x, y, w, h):
                    hit = True
                    break

            if not hit:
                for (x, y, w, h) in self.mains:
                    if image.collision(x, y, w, h):
                        hit = True
                        break

            if hit:
                image.image = image.image_touche
            else:
                image.image = image.image_normale

            image.show(frame)

        # Supprimer les objects sorties de l'écran
        self.objects = [
            image for image in self.objects
            if image.visible
        ]

    # Fonction qui permet d'appliquer les filtres sur les visages détectés
    def apply_filters(self, frame, visages):
        for (x, y, w, h) in visages:
            if self.wood_actif and self.wood is not None:
                wood_w = int(w * 1.8)
                wood_h = int(wood_w * self.wood.shape[0] / self.wood.shape[1])

                pos_x = x + (w - wood_w) // 2
                pos_y = y - int(h * 0.8)

                # Redimensionner l'image du bois
                wood_resized = cv.resize(self.wood, (wood_w, wood_h))

                overlay_transparent(
                    frame,
                    wood_resized,
                    pos_x,
                    pos_y
                )

            if self.nose_actif and self.nose is not None:
                nose_w = int(w * 0.80)
                nose_h = int(nose_w * self.nose.shape[0] / self.nose.shape[1])

                pos_x = x + (w - nose_w) // 2
                pos_y = y + int(h * 0.35)

                # Redimensionner l'image du bruit
                nose_resized = cv.resize(self.nose, (nose_w, nose_h))

                overlay_transparent(
                    frame,
                    nose_resized,
                    pos_x,
                    pos_y
                )  

    # Fonction qui permet tout simplement d'appliquer tout les filtres sur une frame
    def apply(self, frame):
        gris = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        visages = self.detecteur.detectMultiScale(
            gris,
            1.1,
            5
        )

        # Ici on appelle la fonction qui gére les mains
        self.manage_hands(frame, visages)

        # Ici on appelle la fonction qui gére les objets en mouvement
        self.manage_objects(frame, visages)

        # Ici on appelle la fonction qui gére les filtres sur le visage
        self.apply_filters(frame, visages)

        # Filtre dessin au crayon appliqué à toute l'image
        if self.crayon_actif:
            crayon, crayon_gray = cv.pencilSketch(
                frame,
                sigma_s=60,
                sigma_r=0.07,
                shade_factor=0.05
            )

            frame = cv.cvtColor(crayon, cv.COLOR_GRAY2BGR)

        return frame
    
    # Fonction qui permet de changer l'état d'un filtre 
    def change_state(self, nom):
        if nom == "wood":
            self.wood_actif = not self.wood_actif
            return self.wood_actif
        if nom == "nose":
            self.nose_actif = not self.nose_actif
            return self.nose_actif
        if nom == "crayon":
            self.crayon_actif = not self.crayon_actif
            return self.crayon_actif