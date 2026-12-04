"""TP4 — Extraction des primitives et segmentation d'images."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from scipy.cluster.vq import kmeans2, vq

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from skimage.filters import threshold_otsu
except ImportError:
    threshold_otsu = None


def mire():
    """Image synthétique 512 × 512, à fond clair et objets disjoints."""
    image = Image.new("RGB", (512, 512), (237, 240, 243))
    dessin = ImageDraw.Draw(image)
    dessin.ellipse((43, 120, 271, 348), fill=(40, 102, 174))
    dessin.ellipse((68, 139, 246, 320), fill=(63, 133, 201))
    dessin.ellipse((97, 165, 164, 218), fill=(103, 165, 219))
    dessin.rounded_rectangle((315, 94, 466, 224), radius=18, fill=(181, 38, 47))
    dessin.rounded_rectangle((327, 104, 449, 201), radius=12, fill=(210, 54, 61))
    dessin.polygon([(318, 394), (428, 277), (477, 439)], fill=(41, 124, 76))
    dessin.polygon([(344, 386), (423, 303), (459, 420)], fill=(58, 147, 87))
    return np.asarray(image)


def charger_image(chemin):
    if chemin is None:
        return mire()
    with Image.open(chemin) as image:
        return np.asarray(ImageOps.pad(
            ImageOps.exif_transpose(image).convert("RGB"), (512, 512),
            method=Image.Resampling.LANCZOS, color=(237, 240, 243),
        ))


def niveaux_gris(rgb):
    if cv2 is not None:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.asarray(Image.fromarray(rgb).convert("L"))


def seuillage(gris, seuil, inverse=False):
    if cv2 is not None:
        mode = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
        return cv2.threshold(gris, seuil, 255, mode)[1]
    masque = gris <= seuil if inverse else gris > seuil
    return masque.astype(np.uint8) * 255


def superposer_contours(rgb, binaire):
    sortie = rgb.copy()
    if cv2 is not None:
        contours, _ = cv2.findContours(binaire, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(sortie, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        masque = binaire > 0
        bord = masque & ~ndimage.binary_erosion(masque, border_value=1)
        sortie[ndimage.binary_dilation(bord)] = (0, 255, 0)
    return sortie


def segmentation_kmeans(rgb, k):
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    if cv2 is not None:
        cv2.setRNGSeed(42)
        criteres = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        erreur, classes, centres = cv2.kmeans(
            pixels, k, None, criteres, 10, cv2.KMEANS_PP_CENTERS,
        )
        classes = classes.ravel()
    else:
        rng = np.random.default_rng(42)
        echantillon = pixels[rng.choice(len(pixels), 16000, replace=False)]
        uniques = np.unique(echantillon, axis=0)
        k = min(k, len(uniques))
        centres, _ = kmeans2(echantillon, k, iter=40, minit="++", seed=42)
        classes, distances = vq(pixels, centres)
        erreur = np.square(distances, dtype=np.float64).sum()
    palette = np.rint(centres).clip(0, 255).astype(np.uint8)
    return palette[classes].reshape(rgb.shape), float(erreur / len(pixels))


def isoler(rgb, masque):
    if cv2 is not None:
        return cv2.bitwise_and(rgb, rgb, mask=masque)
    return np.where(masque[..., None] != 0, rgb, 0)


def masque_par_contours(binaire):
    if cv2 is not None:
        bords = cv2.dilate(cv2.Canny(binaire, 0, 255), None, iterations=1)
        contours, _ = cv2.findContours(bords, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        masque = np.zeros_like(binaire)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(masque, [contour], -1, 255, cv2.FILLED)
        return bords, masque

    # Sur le masque binaire, on peut reconstruire les régions fermées à
    # partir de leur frontière morphologique. Cette variante ne calcule pas Canny.
    objet = binaire > 0
    voisinage = np.ones((3, 3), dtype=bool)
    bord = objet ^ ndimage.binary_erosion(objet, structure=voisinage, border_value=1)
    bords = ndimage.binary_dilation(bord, structure=voisinage)
    regions = ndimage.binary_fill_holes(bords)
    labels, nombre = ndimage.label(regions, structure=voisinage)
    masque = np.zeros_like(binaire)
    if nombre:
        aires = np.bincount(labels.ravel())[1:]
        masque[labels == (1 + aires.argmax())] = 255
    return bords.astype(np.uint8) * 255, masque


def otsu(gris):
    if threshold_otsu is not None:
        return int(threshold_otsu(gris))
    if cv2 is not None:
        seuil, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return int(seuil)
    histogramme = np.bincount(gris.ravel(), minlength=256).astype(np.float64)
    poids = histogramme.cumsum()
    moments = (histogramme * np.arange(256)).cumsum()
    diviseur = poids * (poids[-1] - poids)
    scores = np.zeros_like(poids)
    numerateur = (moments[-1] * poids - poids[-1] * moments) ** 2
    np.divide(numerateur, diviseur, out=scores, where=diviseur > 0)
    if not np.any(diviseur > 0):
        return int(gris.flat[0])
    return int(scores.argmax())


def masque_couleur(rgb, bas=(150, 15, 20), haut=(230, 75, 90)):
    bas, haut = np.array(bas, np.uint8), np.array(haut, np.uint8)
    if cv2 is not None:
        return cv2.inRange(rgb, bas, haut)
    return np.all((rgb >= bas) & (rgb <= haut), axis=2).astype(np.uint8) * 255


def planche(chemin, panneaux, colonnes, titre):
    lignes = (len(panneaux) + colonnes - 1) // colonnes
    fig, axes = plt.subplots(
        lignes, colonnes, figsize=(3.1 * colonnes, 3.3 * lignes),
        squeeze=False, layout="constrained",
    )
    for axe in axes.flat:
        axe.axis("off")
    for axe, (image, legende) in zip(axes.flat, panneaux):
        axe.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=255)
        axe.set_title(legende, fontsize=10)
    fig.suptitle(titre, fontsize=14)
    fig.savefig(chemin, dpi=135, facecolor="white")
    plt.close(fig)


def executer(chemin_image=None, dossier=None):
    destination = Path(dossier or Path(__file__).resolve().parent / "resultats")
    destination.mkdir(parents=True, exist_ok=True)
    rgb = charger_image(chemin_image)
    gris = niveaux_gris(rgb)
    binaire = seuillage(gris, 150)
    trace = superposer_contours(rgb, binaire)
    chemin_trace = destination / "image_resultat.jpg"
    if cv2 is not None:
        rgb_bgr = cv2.cvtColor(trace, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(chemin_trace), rgb_bgr):
            raise OSError(f"Impossible d’enregistrer {chemin_trace}")
    else:
        Image.fromarray(trace).save(chemin_trace, quality=94)
    planche(destination / "01_contours.png", [
        (rgb, "Image d’entrée"), (gris, "Niveaux de gris"),
        (binaire, "Seuillage : gris > 150"), (trace, "Contours superposés"),
    ], 4, "Détection de contours")

    groupes = {k: segmentation_kmeans(rgb, k) for k in (2, 4, 6)}
    planche(destination / "02_kmeans.png", [(rgb, "Image d’entrée")] + [
        (image, f"K = {k} · erreur/pixel = {erreur:.1f}")
        for k, (image, erreur) in groupes.items()
    ], 4, "Segmentation par K-means")

    moyenne = float(gris.mean())
    masque_moyen = seuillage(gris, moyenne, inverse=True)
    bords, masque_contour = masque_par_contours(masque_moyen)
    planche(destination / "03_segmentation_contours.png", [
        (masque_moyen, f"Seuil moyen inversé : {moyenne:.1f}"),
        (bords, "Bords dilatés"), (masque_contour, "Plus grande région"),
        (isoler(rgb, masque_contour), "Segment retenu"),
    ], 4, "Segmentation par contour")

    seuil = otsu(gris)
    masque_otsu = seuillage(gris, seuil, inverse=True)
    masque_rouge = masque_couleur(rgb)
    planche(destination / "04_otsu_et_couleur.png", [
        (gris, "Image en gris"), (masque_otsu, f"Masque d’Otsu : gris ≤ {seuil}"),
        (isoler(rgb, masque_otsu), "Segmentation d’Otsu"),
        (rgb, "Image en RGB"), (masque_rouge, "Masque dans la plage rouge"),
        (isoler(rgb, masque_rouge), "Segmentation par couleur"),
    ], 3, "Seuillage automatique et masquage RGB")

    mesures = {
        "moyenne": moyenne, "otsu": seuil,
        "part_contour": 100 * np.count_nonzero(masque_contour) / gris.size,
        "part_otsu": 100 * np.count_nonzero(masque_otsu) / gris.size,
        "part_rouge": 100 * np.count_nonzero(masque_rouge) / gris.size,
        "erreurs": {k: erreur for k, (_, erreur) in groupes.items()},
        "backend": "OpenCV + scikit-image" if cv2 is not None and threshold_otsu is not None
        else ("OpenCV" if cv2 is not None else
              ("SciPy + scikit-image" if threshold_otsu is not None else "NumPy / SciPy")),
    }
    print(mesures)
    return mesures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Image personnelle à la place de la mire")
    parser.add_argument("--sortie", type=Path, help="Dossier des images produites")
    args = parser.parse_args()
    executer(args.image, args.sortie)
