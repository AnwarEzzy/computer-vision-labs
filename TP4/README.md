# TP4 — Extraction des primitives

[Compte rendu PDF](Compte_rendu_TP4_Anwar_Ezzirani.pdf)

Le programme compare la détection de contours et quatre segmentations sur une mire synthétique de 512 × 512 pixels. La mire est générée par le programme, puisque les images d’exemple ne sont pas jointes à l’énoncé.

Depuis le dossier TP4 :

    python -m pip install -r requirements.txt
    python TP4_Anwar_Ezzirani_G4.py

Les figures et la superposition des contours sont écrites dans [resultats/](resultats/). Pour tester une autre image, utiliser l’option `--image chemin/vers/image.jpg`. Les bornes RGB sont réglées pour le rouge de la mire et peuvent être adaptées dans la fonction `masque_couleur`.
