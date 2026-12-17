# -----------------------------------------------------
# --------------------- IMPORT ------------------------
# -----------------------------------------------------

import tkinter as tk
from tkinter import messagebox
import cv2 as cv
from PIL import Image, ImageTk

from filtres import Filtres

# -----------------------------------------------------
# --------------------- CONFIG ------------------------
# -----------------------------------------------------

LARGEUR, HAUTEUR = 960, 540

# -----------------------------------------------------
# ------------------ APPLICATION ----------------------
# -----------------------------------------------------

class Application:
    def __init__(self, fenetre):

        # Fenêtre principale
        self.fenetre = fenetre
        self.fenetre.title("MerryChristmas.exe")

        self.filtres = Filtres()
        self.capture = None
        self.image_tk = None

        # Canvas pour afficher la vidéo
        self.canvas = tk.Canvas(fenetre, width=LARGEUR, height=HAUTEUR, bg="black")
        self.canvas.pack()

        cadre = tk.Frame(fenetre)
        cadre.pack(pady=10)

        # Boutons pour activer/désactiver les filtres
        # Les boutons si dessous appellent une fonction qui permet de faire des actions avec les filtres
        self.btn_bois = tk.Button(cadre, text="Deer wood : OFF", width=18, command=lambda: self.change_state("wood", self.btn_bois, "Deer wood"))
        self.btn_bois.grid(row=0, column=0, padx=5)

        self.btn_nez = tk.Button(cadre, text="Red nose : OFF", width=18, command=lambda: self.change_state("nose", self.btn_nez, "Red nose"))
        self.btn_nez.grid(row=0, column=1, padx=5)

        # Permet de tout supprimer les objets et les filtres
        tk.Button(cadre, text="Delete all", width=18, command=self.remove_all).grid(row=0, column=3, padx=5)

        # Les 2 boutons qui permettent de faire apparaitre des objets en mouvement
        tk.Button(cadre, text="Left to right", width=18, command=lambda: self.filtres.add_object("horizontal", LARGEUR, HAUTEUR)).grid(row=1, column=0, padx=5, pady=5)
        tk.Button(cadre, text="Top to bottom", width=18, command=lambda: self.filtres.add_object("vertical", LARGEUR, HAUTEUR)).grid(row=1, column=1, padx=5, pady=5)

        # Bouton filtre crayon
        self.btn_crayon = tk.Button(cadre, text="Crayon : OFF", width=18, command=lambda: self.change_state("crayon", self.btn_crayon, "Crayon"))
        self.btn_crayon.grid(row=0, column=2, padx=5)
        
        self.start()

    # Fonction qui permet de changer l'état d'un filtre
    def change_state(self, nom, bouton, libelle):
        actif = self.filtres.change_state(nom)
        bouton.config(text=f"{libelle} : {'ON' if actif else 'OFF'}")

    # Fonction qui permet de supprimer tout les filtres et objets
    def remove_all(self):
        self.filtres.remove_all()
        self.btn_bois.config(text="Deer wood : OFF")
        self.btn_nez.config(text="Red noise : OFF")
        self.btn_crayon.config(text="Crayon : OFF")

    # Fonction qui permet de démarrer la caméra et de lire le flux vidéo
    def start(self):
        self.capture = cv.VideoCapture(0)

        # Définir la résolution de la caméra
        self.capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

        if not self.capture.isOpened():
            messagebox.showerror("Erreur", "Impossible d'ouvrir la caméra.")
            return

        self.read()

    # Fonction qui permet de lire le flux vidéo et d'appliquer les filtres
    def read(self):
        succes, frame = self.capture.read()

        if not succes:
            self.fenetre.after(30, self.read)
            return

        # Redimensionnement de l'image
        frame = cv.resize(frame, (LARGEUR, HAUTEUR))

        # Application des filtres
        frame = self.filtres.apply(frame)

        # Conversion BGR vers RGB
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        # Affichage dans Tkinter
        self.image_tk = ImageTk.PhotoImage(Image.fromarray(rgb))

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.image_tk)

        # Actualisation du flux (environ 30 FPS)
        self.fenetre.after(30, self.read)

    def close(self):
        if self.capture is not None:
            self.capture.release()
        self.fenetre.destroy()

# -----------------------------------------------------
# --------------------- MAIN --------------------------
# -----------------------------------------------------

if __name__ == "__main__":
    fenetre = tk.Tk()
    application = Application(fenetre)
    fenetre.protocol("WM_DELETE_WINDOW", application.close)
    fenetre.mainloop()