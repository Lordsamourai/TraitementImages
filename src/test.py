
import tkinter as tk
from tkinter import messagebox

import cv2 as cv
from PIL import Image, ImageTk

# importation de la classe filtres
from filtres import Filtres, VIDEO_PATH

LARGEUR, HAUTEUR = 800, 500

class Application:
    def __init__(self, fenetre):
        self.fenetre = fenetre
        self.fenetre.title("MerryChristmas.exe")

        self.filtres = Filtres()
        self.capture = None
        self.image_tk = None

        # --- Interface ---
        self.canvas = tk.Canvas(fenetre, width=LARGEUR, height=HAUTEUR, bg="black")
        self.canvas.pack()

        cadre = tk.Frame(fenetre)
        cadre.pack(pady=10)

        self.btn_bois = tk.Button(cadre, text="Deer wood : OFF", width=18, command=lambda: self.basculer("wood", self.btn_bois, "Deer wood"))
        self.btn_bois.grid(row=0, column=0, padx=5)

        self.btn_nez = tk.Button(cadre, text="Red noise : OFF", width=18, command=lambda: self.basculer("noise", self.btn_nez, "Red noise"))
        self.btn_nez.grid(row=0, column=1, padx=5)

        tk.Button(cadre, text="Delete all", width=18, command=self.tout_retirer).grid(row=0, column=3, padx=5)

        tk.Button(cadre, text="Left to right", width=18, command=lambda: self.filtres.ajouter_objet("left_to_right", LARGEUR, HAUTEUR)).grid(row=1, column=0, padx=5, pady=5)

        tk.Button(cadre, text="Top to bottom", width=18, command=lambda: self.filtres.ajouter_objet("top_to_bottom", LARGEUR, HAUTEUR)).grid(row=1, column=1, padx=5, pady=5)

        self.lancer_video()

    # --- Boutons ---
    def basculer(self, nom, bouton, libelle):
        actif = self.filtres.basculer(nom)
        bouton.config(text=f"{libelle} : {'ON' if actif else 'OFF'}")

    def tout_retirer(self):
        self.filtres.tout_retirer()
        self.btn_bois.config(text="Deer wood : OFF")
        self.btn_nez.config(text="Red noise : OFF")

    # --- Vidéo ---
    def lancer_video(self):
        self.capture = cv.VideoCapture(str(VIDEO_PATH))
        if not self.capture.isOpened():
            messagebox.showerror("Erreur", f"Impossible d'ouvrir :\n{VIDEO_PATH}")
            return
        self.lire_image_video()

    def lire_image_video(self):
        succes, frame = self.capture.read()

        if not succes:
            self.capture.set(cv.CAP_PROP_POS_FRAMES, 0)  # on reboucle
            self.fenetre.after(30, self.lire_image_video)
            return

        frame = cv.resize(frame, (LARGEUR, HAUTEUR))
        frame = self.filtres.appliquer(frame)

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        self.image_tk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.image_tk)

        self.fenetre.after(30, self.lire_image_video)

    def fermer(self):
        if self.capture is not None:
            self.capture.release()
        self.fenetre.destroy()


if __name__ == "__main__":
    fenetre = tk.Tk()
    application = Application(fenetre)
    fenetre.protocol("WM_DELETE_WINDOW", application.fermer)
    fenetre.mainloop()
