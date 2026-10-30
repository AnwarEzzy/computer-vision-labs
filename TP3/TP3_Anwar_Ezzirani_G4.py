"""TP n°3 — Analyse d'image : opérations et primitives.

Auteur : Anwar Ezzirani — Groupe G4

Le programme réalise les transformations géométriques, l'amélioration du
contraste, le seuillage, les opérations morphologiques et les opérations
arithmétiques demandées. OpenCV est utilisé lorsqu'il est disponible ; une
implémentation NumPy/SciPy équivalente permet aussi d'exécuter le TP sans lui.

Exécution :
    python TP3_Anwar_Ezzirani_G4.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_opening,
    rotate as scipy_rotate,
    uniform_filter,
)

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


RACINE = Path(__file__).resolve().parent
DEPOT = RACINE.parent


def charger_rgb(chemin: str | Path) -> np.ndarray:
    """Charge une image sous forme RGB uint8."""
    with Image.open(chemin) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def redimensionner(image: np.ndarray, taille: tuple[int, int]) -> np.ndarray:
    """Redimensionne vers (largeur, hauteur), comme cv2.resize."""
    if cv2 is not None:
        return cv2.resize(image, taille, interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(image)
    return np.asarray(pil.resize(taille, Image.Resampling.LANCZOS), dtype=np.uint8)


def tourner(image: np.ndarray, angle: float) -> np.ndarray:
    """Effectue une rotation autour du centre sans modifier la taille."""
    hauteur, largeur = image.shape[:2]
    if cv2 is not None:
        matrice = cv2.getRotationMatrix2D((largeur / 2, hauteur / 2), angle, 1)
        return cv2.warpAffine(image, matrice, (largeur, hauteur))
    resultat = scipy_rotate(image, angle, reshape=False, order=1, mode="constant", cval=0)
    return np.rint(resultat).clip(0, 255).astype(np.uint8)


def retourner_horizontalement(image: np.ndarray) -> np.ndarray:
    """Retourne l'image de gauche à droite (équivalent cv2.flip(..., 1))."""
    return np.fliplr(image).copy()


def retourner_verticalement(image: np.ndarray) -> np.ndarray:
    """Retourne l'image de haut en bas (équivalent cv2.flip(..., 0))."""
    return np.flipud(image).copy()


def niveau_de_gris(image: np.ndarray) -> np.ndarray:
    rgb = image[..., :3].astype(np.float64)
    gris = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return np.rint(gris).clip(0, 255).astype(np.uint8)


def image_canal(image: np.ndarray, indice: int) -> np.ndarray:
    resultat = np.zeros_like(image)
    resultat[..., indice] = image[..., indice]
    return resultat


def cadrer(image: np.ndarray, largeur: int = 5) -> np.ndarray:
    """Ajoute un cadre blanc puis un fin contour noir à une sous-image."""
    pil = Image.fromarray(image)
    pil = ImageOps.expand(pil, border=largeur, fill=(255, 255, 255))
    pil = ImageOps.expand(pil, border=2, fill=(0, 0, 0))
    return np.asarray(pil, dtype=np.uint8)


def egaliser_histogramme(image: np.ndarray) -> np.ndarray:
    """Égalisation globale de l'histogramme d'une image uint8."""
    if cv2 is not None:
        return cv2.equalizeHist(image)
    hist = np.bincount(image.ravel(), minlength=256)
    cdf = hist.cumsum()
    non_nuls = cdf[cdf > 0]
    if non_nuls.size == 0 or non_nuls[-1] == non_nuls[0]:
        return image.copy()
    lut = np.rint((cdf - non_nuls[0]) * 255 / (non_nuls[-1] - non_nuls[0]))
    return np.clip(lut, 0, 255).astype(np.uint8)[image]


def _lut_clahe(tuile: np.ndarray, clip_limit: float) -> np.ndarray:
    histogramme = np.bincount(tuile.ravel(), minlength=256).astype(np.int64)
    limite = max(1, int(clip_limit * tuile.size / 256))
    exces = np.maximum(histogramme - limite, 0)
    histogramme = np.minimum(histogramme, limite)
    total_exces = int(exces.sum())
    histogramme += total_exces // 256
    reste = total_exces % 256
    if reste:
        indices = np.linspace(0, 255, reste, dtype=int)
        histogramme[indices] += 1
    cdf = histogramme.cumsum()
    return np.rint(cdf * 255 / cdf[-1]).clip(0, 255).astype(np.uint8)


def appliquer_clahe(
    image: np.ndarray, clip_limit: float = 2.0, grille: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Applique CLAHE avec interpolation bilinéaire entre les tuiles."""
    if cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grille)
        return clahe.apply(image)

    hauteur, largeur = image.shape
    nx, ny = grille
    bornes_x = np.linspace(0, largeur, nx + 1, dtype=int)
    bornes_y = np.linspace(0, hauteur, ny + 1, dtype=int)
    centres_x = (bornes_x[:-1] + bornes_x[1:] - 1) / 2
    centres_y = (bornes_y[:-1] + bornes_y[1:] - 1) / 2
    luts = np.zeros((ny, nx, 256), dtype=np.uint8)
    for iy in range(ny):
        for ix in range(nx):
            tuile = image[bornes_y[iy] : bornes_y[iy + 1], bornes_x[ix] : bornes_x[ix + 1]]
            luts[iy, ix] = _lut_clahe(tuile, clip_limit)

    resultat = np.zeros_like(image)
    for y in range(hauteur):
        y1 = int(np.searchsorted(centres_y, y, side="right"))
        y0 = max(0, y1 - 1)
        y1 = min(ny - 1, y1)
        wy = 0.0 if y0 == y1 else (y - centres_y[y0]) / (centres_y[y1] - centres_y[y0])
        wy = float(np.clip(wy, 0, 1))
        for x in range(largeur):
            x1 = int(np.searchsorted(centres_x, x, side="right"))
            x0 = max(0, x1 - 1)
            x1 = min(nx - 1, x1)
            wx = 0.0 if x0 == x1 else (x - centres_x[x0]) / (centres_x[x1] - centres_x[x0])
            wx = float(np.clip(wx, 0, 1))
            valeur = image[y, x]
            haut = (1 - wx) * luts[y0, x0, valeur] + wx * luts[y0, x1, valeur]
            bas = (1 - wx) * luts[y1, x0, valeur] + wx * luts[y1, x1, valeur]
            resultat[y, x] = np.uint8(np.clip(round((1 - wy) * haut + wy * bas), 0, 255))
    return resultat


def seuillage_fixe(image: np.ndarray, seuil: int = 128) -> np.ndarray:
    return np.where(image < seuil, 0, 255).astype(np.uint8)


def seuil_otsu(image: np.ndarray) -> tuple[int, np.ndarray]:
    """Calcule automatiquement le seuil maximisant la variance inter-classes."""
    if cv2 is not None:
        valeur, resultat = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return int(valeur), resultat
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    probabilites = hist / image.size
    omega = np.cumsum(probabilites)
    mu = np.cumsum(probabilites * np.arange(256))
    mu_total = mu[-1]
    denominateur = omega * (1 - omega)
    variance = np.zeros(256)
    valide = denominateur > 0
    variance[valide] = ((mu_total * omega[valide] - mu[valide]) ** 2) / denominateur[valide]
    seuil = int(np.argmax(variance))
    return seuil, np.where(image > seuil, 255, 0).astype(np.uint8)


def contraste_rms(image: np.ndarray) -> float:
    return float(np.std(image.astype(np.float64)))


def contraste_local(image: np.ndarray, taille: int = 15) -> float:
    valeurs = image.astype(np.float64)
    moyenne = uniform_filter(valeurs, size=taille, mode="reflect")
    moyenne_carre = uniform_filter(valeurs**2, size=taille, mode="reflect")
    ecart_type = np.sqrt(np.maximum(moyenne_carre - moyenne**2, 0))
    return float(ecart_type.mean())


def noyaux_structurants(taille: int = 5) -> dict[str, np.ndarray]:
    if taille % 2 == 0:
        raise ValueError("La taille doit être impaire.")
    if cv2 is not None:
        return {
            "Rectangulaire": cv2.getStructuringElement(cv2.MORPH_RECT, (taille, taille)),
            "Elliptique": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille, taille)),
            "Croix": cv2.getStructuringElement(cv2.MORPH_CROSS, (taille, taille)),
        }
    rect = np.ones((taille, taille), dtype=np.uint8)
    rayon = taille // 2
    yy, xx = np.ogrid[-rayon : rayon + 1, -rayon : rayon + 1]
    ellipse = ((xx / rayon) ** 2 + (yy / rayon) ** 2 <= 1.25).astype(np.uint8)
    croix = np.zeros((taille, taille), dtype=np.uint8)
    croix[rayon, :] = 1
    croix[:, rayon] = 1
    return {"Rectangulaire": rect, "Elliptique": ellipse, "Croix": croix}


def morphologie(image: np.ndarray, noyau: np.ndarray) -> dict[str, np.ndarray]:
    binaire = image > 0
    structure = noyau.astype(bool)
    if cv2 is not None:
        return {
            "Érosion": cv2.erode(image, noyau, iterations=1),
            "Dilatation": cv2.dilate(image, noyau, iterations=1),
            "Ouverture": cv2.morphologyEx(image, cv2.MORPH_OPEN, noyau),
            "Fermeture": cv2.morphologyEx(image, cv2.MORPH_CLOSE, noyau),
        }
    return {
        "Érosion": (binary_erosion(binaire, structure=structure) * 255).astype(np.uint8),
        "Dilatation": (binary_dilation(binaire, structure=structure) * 255).astype(np.uint8),
        "Ouverture": (binary_opening(binaire, structure=structure) * 255).astype(np.uint8),
        "Fermeture": (binary_closing(binaire, structure=structure) * 255).astype(np.uint8),
    }


def addition_ponderee(image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.addWeighted(image1, 0.5, image2, 0.5, 0)
    return np.rint(0.5 * image1.astype(float) + 0.5 * image2.astype(float)).clip(0, 255).astype(np.uint8)


def soustraction_saturee(image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.subtract(image1, image2)
    return np.clip(image1.astype(np.int16) - image2.astype(np.int16), 0, 255).astype(np.uint8)


def _montrer(axe, image: np.ndarray, titre: str, gris: bool = False) -> None:
    axe.imshow(image, cmap="gray" if gris else None, vmin=0 if gris else None, vmax=255 if gris else None)
    axe.set_title(titre, fontsize=9)
    axe.axis("off")


def executer(dossier_sortie: str | Path = RACINE / "resultats") -> dict[str, float]:
    sortie = Path(dossier_sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    source1 = DEPOT / "TP1" / "Lenna_(test_image).png"
    source2 = DEPOT / "TP2" / "resultats" / "image_test_utilisee.png"
    source3 = DEPOT / "TP1" / "resultats" / "negatif.png"
    for source in (source1, source2, source3):
        if not source.exists():
            raise FileNotFoundError(f"Image nécessaire introuvable : {source}")

    image = charger_rgb(source1)
    petite = redimensionner(image, (54, 54))
    Image.fromarray(petite).save(sortie / "image_redimensionnee_54x54.png")

    # 1. Transformations des trois composantes RGB.
    canaux = [image_canal(image, i) for i in range(3)]
    angles = (30, 60, 90)
    rotations = [tourner(canal, angle) for canal, angle in zip(canaux, angles)]
    fig, axes = plt.subplots(2, 4, figsize=(14, 8))
    _montrer(axes[0, 0], image, "Image originale")
    _montrer(axes[1, 0], petite, "Redimensionnement 54×54")
    noms = ("Rouge", "Vert", "Bleu")
    for col, (canal, rotation, nom, angle) in enumerate(zip(canaux, rotations, noms, angles), 1):
        _montrer(axes[0, col], canal, f"Composante {nom}")
        _montrer(axes[1, col], rotation, f"{nom} — rotation {angle}°")
    fig.suptitle("Partie 1 — Redimensionnement, composantes et rotations", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.0)
    fig.savefig(sortie / "01_transformations_rotations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for col, (canal, nom) in enumerate(zip(canaux, noms)):
        _montrer(axes[0, col], retourner_horizontalement(canal), f"{nom} — horizontal")
        _montrer(axes[1, col], retourner_verticalement(canal), f"{nom} — vertical")
    fig.suptitle("Partie 1 — Retournements des composantes RGB", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(sortie / "02_retournements_rgb.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    positions = [(50, 50), (180, 80), (300, 180), (400, 350)]
    sous_images = [image[y : y + 50, x : x + 50] for x, y in positions]
    agrandies = [redimensionner(sous_image, (100, 100)) for sous_image in sous_images]
    cadrees = [cadrer(sous_image) for sous_image in agrandies]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for col in range(4):
        _montrer(axes[0, col], sous_images[col], f"Sous-image {col + 1} — 50×50")
        _montrer(axes[1, col], agrandies[col], "Redimensionnée 100×100")
        _montrer(axes[2, col], cadrees[col], "Cadrée")
    fig.suptitle("Partie 1 — Découpage, redimensionnement et cadrage", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(sortie / "03_decoupage_sous_images.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Égalisation globale et CLAHE.
    gris = niveau_de_gris(image)
    egalisee = egaliser_histogramme(gris)
    clahe = appliquer_clahe(gris, clip_limit=2.0, grille=(8, 8))
    metriques = {
        "RMS original": contraste_rms(gris),
        "RMS égalisation": contraste_rms(egalisee),
        "RMS CLAHE": contraste_rms(clahe),
        "Local original": contraste_local(gris),
        "Local égalisation": contraste_local(egalisee),
        "Local CLAHE": contraste_local(clahe),
    }
    meilleure = clahe if metriques["Local CLAHE"] >= metriques["Local égalisation"] else egalisee
    meilleure_methode = "CLAHE" if meilleure is clahe else "Égalisation globale"

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, (donnees, titre) in enumerate(
        [(gris, "Originale"), (egalisee, "Égalisation globale"), (clahe, "CLAHE")]
    ):
        _montrer(axes[0, col], donnees, f"{titre}\ncontraste local={contraste_local(donnees):.2f}", True)
        axes[1, col].plot(np.bincount(donnees.ravel(), minlength=256), color="black", linewidth=1)
        axes[1, col].set_title(f"Histogramme — {titre}", fontsize=9)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].grid(alpha=0.2)
    fig.suptitle("Partie 2 — Égalisation du contraste", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(sortie / "04_egalisation_contraste.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    binaire_128 = seuillage_fixe(meilleure, 128)
    valeur_otsu, binaire_otsu = seuil_otsu(meilleure)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    _montrer(axes[0], meilleure, f"Image la plus contrastée : {meilleure_methode}", True)
    _montrer(axes[1], binaire_128, "Seuillage manuel : 128", True)
    _montrer(axes[2], binaire_otsu, f"Seuillage automatique d’Otsu : {valeur_otsu}", True)
    fig.suptitle("Partie 2 — Comparaison de deux méthodes de seuillage", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(sortie / "05_seuillage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Morphologie avec trois éléments structurants.
    noyaux = noyaux_structurants(5)
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    compte_pixels: dict[str, float] = {}
    for ligne, (nom_noyau, noyau) in enumerate(noyaux.items()):
        operations = morphologie(binaire_otsu, noyau)
        _montrer(axes[ligne, 0], binaire_otsu, f"Entrée — noyau {nom_noyau}", True)
        for col, (nom_operation, resultat) in enumerate(operations.items(), 1):
            _montrer(axes[ligne, col], resultat, nom_operation, True)
            compte_pixels[f"{nom_noyau} - {nom_operation}"] = float(np.count_nonzero(resultat))
    fig.suptitle("Partie 3 — Opérateurs morphologiques et noyaux 5×5", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(sortie / "06_morphologie.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Addition et soustraction de trois images redimensionnées.
    taille = (300, 300)
    image1 = redimensionner(charger_rgb(source1), taille)
    image2 = redimensionner(charger_rgb(source2), taille)
    image3 = redimensionner(charger_rgb(source3), taille)
    somme_12 = addition_ponderee(image1, image2)
    somme_123 = addition_ponderee(somme_12, image3)
    difference = soustraction_saturee(image1, somme_12)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    elements = [
        (image1, "Image 1"), (image2, "Image 2"), (somme_12, "Addition pondérée 1 + 2"),
        (image3, "Image 3"), (somme_123, "Deuxième addition + image 3"),
        (difference, "Soustraction saturée image 1 − somme"),
    ]
    for axe, (donnees, titre) in zip(axes.flat, elements):
        _montrer(axe, donnees, titre)
    fig.suptitle("Partie 4 — Addition et soustraction d’images", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(sortie / "07_addition_soustraction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with (sortie / "mesures.csv").open("w", newline="", encoding="utf-8-sig") as fichier:
        writer = csv.writer(fichier, delimiter=";")
        writer.writerow(["Mesure", "Valeur"])
        for nom, valeur in metriques.items():
            writer.writerow([nom, f"{valeur:.4f}"])
        writer.writerow(["Méthode au meilleur contraste local", meilleure_methode])
        writer.writerow(["Seuil Otsu", valeur_otsu])
        for nom, valeur in compte_pixels.items():
            writer.writerow([f"Pixels blancs {nom}", int(valeur)])

    backend = "OpenCV" if cv2 is not None else "NumPy/SciPy (équivalent OpenCV)"
    print(f"Backend : {backend}")
    print(f"Image principale : {source1.name} — {image.shape}")
    print(f"Meilleure amélioration du contraste local : {meilleure_methode}")
    print(f"Contraste local — original={metriques['Local original']:.2f}, égalisation={metriques['Local égalisation']:.2f}, CLAHE={metriques['Local CLAHE']:.2f}")
    print(f"Seuil automatique d'Otsu : {valeur_otsu}")
    print(f"Résultats : {sortie.resolve()}")
    return metriques


def main() -> None:
    parser = argparse.ArgumentParser(description="Solution complète du TP3 de vision artificielle")
    parser.add_argument("--sortie", default=str(RACINE / "resultats"), help="Dossier des résultats")
    args = parser.parse_args()
    executer(args.sortie)


if __name__ == "__main__":
    main()
