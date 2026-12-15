import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import cv2
from PIL import Image, ImageTk


# Dossier du programme
DOSSIER_PROJET = Path(__file__).parent

# Vidéo précise
CHEMIN_VIDEO = DOSSIER_PROJET / "" / "video1.mp4"

# Dossier dans lequel l'utilisateur choisira une image
DOSSIER_IMAGES = DOSSIER_PROJET / "images"


class Application:
    def __init__(self, fenetre):
        self.fenetre = fenetre
        self.fenetre.title("Vidéo et images")
        self.fenetre.geometry("800x600")

        self.capture = None
        self.video_active = False
        self.image_tk = None

        self.canvas = tk.Canvas(
            fenetre,
            width=800,
            height=500,
            bg="black"
        )
        self.canvas.pack()

        # Bouton placé au-dessus de la vidéo
        self.bouton_image = tk.Button(
            fenetre,
            text="Choisir une image",
            command=self.choisir_image
        )
        self.bouton_image.place(x=20, y=20)

        self.bouton_image = tk.Button(
            fenetre,
            text="Action 1",
            command=self.choisir_image
        )
        self.bouton_image.place(x=20, y=50)

        self.label_image = tk.Label(
            fenetre,
            text="Aucune image sélectionnée"
        )
        self.label_image.pack(pady=10)

        self.lancer_video()

    def lancer_video(self):
        self.capture = cv2.VideoCapture(str(CHEMIN_VIDEO))

        if not self.capture.isOpened():
            messagebox.showerror(
                "Erreur",
                f"Impossible d'ouvrir :\n{CHEMIN_VIDEO}"
            )
            return

        self.video_active = True
        self.lire_image_video()

    def lire_image_video(self):
        if not self.video_active:
            return

        succes, image = self.capture.read()

        if succes:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (800, 500))

            image_pil = Image.fromarray(image)
            self.image_tk = ImageTk.PhotoImage(image_pil)

            self.canvas.delete("all")
            self.canvas.create_image(
                0,
                0,
                anchor="nw",
                image=self.image_tk
            )

            self.fenetre.after(30, self.lire_image_video)
        else:
            self.capture.release()
            self.video_active = False

    def choisir_image(self):
        chemin_image = filedialog.askopenfilename(
            title="Choisir une image",
            initialdir=str(DOSSIER_IMAGES),
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.gif"),
                ("Tous les fichiers", "*.*")
            ]
        )

        if chemin_image:
            nom_image = Path(chemin_image).name
            self.label_image.config(
                text=f"Image choisie : {nom_image}"
            )

            # Exemple : appeler une fonction avec l'image
            self.traiter_image(chemin_image)

    def traiter_image(self, chemin_image):
        print("Image sélectionnée :", chemin_image)

    def action1(self, chemin_image):
        print("Image sélectionnée :", chemin_image)


fenetre = tk.Tk()
application = Application(fenetre)

fenetre.mainloop()