"""TP5 — Descripteurs LBP et GLCM, gradients de Sobel, Harris et SVM."""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage.feature import graycomatrix, local_binary_pattern
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

PATCH_LBP = np.array([[30, 80, 45], [20, 45, 90], [45, 10, 55]])
IMAGE_GLCM = np.array([[0, 0, 1, 1], [1, 1, 2, 2], [0, 1, 2, 2]], dtype=np.uint8)
IMAGE_SIFT = np.array([
    [62, 73, 83, 101, 110, 98],
    [78, 88, 82, 120, 126, 110],
    [81, 89, 94, 130, 127, 124],
    [92, 78, 87, 141, 135, 119],
    [88, 86, 103, 136, 133, 129],
    [79, 97, 109, 123, 136, 142],
], dtype=np.float64)
IMAGE_HARRIS = np.zeros((5, 5), dtype=np.float64)
IMAGE_HARRIS[1:, 1:] = 200
LISSAGE = np.array([1, 2, 1], dtype=np.float64)
DERIVEE = np.array([-1, 0, 1], dtype=np.float64)


def calculer_lbp(fenetre):
    """Code 3×3 horaire, du coin supérieur gauche au voisin gauche."""
    centre = fenetre[1, 1]
    voisins = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    code = "".join("1" if fenetre[y, x] >= centre else "0" for y, x in voisins)
    return code, int(code, 2)


def calculer_glcm_horizontale(img, nb_niveaux=3):
    """Compte les transitions orientées entre chaque pixel et son voisin droit."""
    matrice = np.zeros((nb_niveaux, nb_niveaux), dtype=np.int64)
    hauteur, largeur = img.shape
    for y in range(hauteur):
        for x in range(largeur - 1):
            matrice[img[y, x], img[y, x + 1]] += 1
    return matrice


def gradients_sobel(image):
    """Convolution séparable sur les deux axes, avec réflexion sans répéter le bord."""
    image = np.asarray(image, dtype=np.float64)

    def convoluer_1d(valeurs, noyau, axe):
        marges = [(0, 0), (0, 0)]
        marges[axe] = (1, 1)
        etendue = np.pad(valeurs, marges, mode="reflect")
        fenetres = sliding_window_view(etendue, 3, axis=axe)
        return np.einsum("...k,k->...", fenetres, noyau[::-1])

    ix = convoluer_1d(convoluer_1d(image, DERIVEE, 1), LISSAGE, 0)
    iy = convoluer_1d(convoluer_1d(image, LISSAGE, 1), DERIVEE, 0)
    return ix, iy


def harris(image, pixel=(2, 2), k=0.05):
    """Intègre les produits des gradients dans une fenêtre 3×3."""
    iy_centre, ix_centre = pixel
    ix, iy = gradients_sobel(image)
    zone = np.s_[iy_centre-1:iy_centre+2, ix_centre-1:ix_centre+2]
    gx, gy = ix[zone], iy[zone]
    produit = np.sum(gx * gy)
    m = np.array([[np.sum(gx**2), produit], [produit, np.sum(gy**2)]])
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    trace = np.trace(m)
    score = det - k * trace**2
    # Pour les données exactes du TD, on distingue les signes autour de zéro.
    if np.isclose(score, 0.0):
        nature = "RÉGION HOMOGÈNE"
    elif score > 0:
        nature = "COIN"
    else:
        nature = "CONTOUR"
    return m, det, trace, score, nature


def exercices():
    binaire, decimal = calculer_lbp(PATCH_LBP)
    assert (binaire, decimal) == ("01111010", 122)
    assert calculer_lbp(PATCH_LBP + 20) == (binaire, decimal)

    glcm = calculer_glcm_horizontale(IMAGE_GLCM)
    reference = graycomatrix(
        IMAGE_GLCM, distances=[1], angles=[0], levels=3,
        symmetric=False, normed=False,
    )[:, :, 0, 0]
    np.testing.assert_array_equal(glcm, reference)
    assert glcm.sum() == 9

    mx = LISSAGE[:, None] @ DERIVEE[None, :]
    my = DERIVEE[:, None] @ LISSAGE[None, :]
    for image in (IMAGE_SIFT, IMAGE_HARRIS):
        ix_full, iy_full = gradients_sobel(image)
        for manuel, noyau in ((ix_full, mx), (iy_full, my)):
            attendu = cv2.filter2D(image, -1, np.flip(noyau), borderType=cv2.BORDER_REFLECT_101)
            np.testing.assert_array_equal(manuel, attendu)

    ix, iy = (g[1:-1, 1:-1] for g in gradients_sobel(IMAGE_SIFT))
    module = np.hypot(ix, iy)
    angles = np.degrees(np.arctan2(iy, ix)) % 360
    m, det, trace, score, nature = harris(IMAGE_HARRIS)
    return {
        "binaire": binaire, "decimal": decimal, "glcm": glcm,
        "mx": mx, "my": my, "ix": ix, "iy": iy, "module": module,
        "angles": angles, "m": m, "det": det, "trace": trace,
        "score": score, "nature": nature,
    }


def extraire_descripteur_lbp(image, p=8, r=1):
    """Histogramme LBP uniforme à P+2 valeurs, normalisé en somme L1."""
    codes = local_binary_pattern(image.astype(np.uint8), p, r, method="uniform")
    histogramme = np.bincount(codes.astype(np.intp).ravel(), minlength=p+2)
    return histogramme / histogramme.sum()


def classification():
    digits = load_digits()
    images, etiquettes = digits.images.astype(np.uint8), digits.target
    indices_train, indices_test = train_test_split(
        np.arange(len(images)), test_size=0.2, random_state=42, stratify=etiquettes,
    )
    representations = {
        "LBP uniforme": np.array([extraire_descripteur_lbp(im) for im in images]),
        "Pixels bruts": images.reshape(len(images), -1),
    }
    np.testing.assert_allclose(representations["LBP uniforme"].sum(axis=1), 1)
    reels = etiquettes[indices_test]
    resultats = {}
    for nom, x in representations.items():
        svm = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
        svm.fit(x[indices_train], etiquettes[indices_train])
        predits = svm.predict(x[indices_test])
        matrice = confusion_matrix(reels, predits, labels=np.arange(10))
        resultats[nom] = {
            "dimension": x.shape[1], "exactitude": accuracy_score(reels, predits),
            "rapport": classification_report(reels, predits, digits=3, zero_division=0),
            "matrice": matrice, "predits": predits,
        }
        assert matrice.sum() == len(indices_test)
    return images[indices_test], reels, len(indices_train), resultats


def figures(dossier, images_test, reels, resultats):
    dossier.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    maximum = max(item["matrice"].max() for item in resultats.values())
    for axe, (nom, item) in zip(axes, resultats.items()):
        cm = item["matrice"]
        axe.imshow(cm, cmap="Blues", vmin=0, vmax=maximum)
        axe.set(title=f"{nom} — {item['exactitude']:.2%}",
                xlabel="Classe prédite", ylabel="Classe réelle",
                xticks=range(10), yticks=range(10))
        for ligne, colonne in np.ndindex(cm.shape):
            valeur = cm[ligne, colonne]
            if valeur:
                axe.text(colonne, ligne, str(valeur), ha="center", va="center",
                         color="white" if valeur > maximum / 2 else "#122849", fontsize=8)
    fig.savefig(dossier / "01_matrices_confusion.png", dpi=165)
    plt.close(fig)

    lbp = resultats["LBP uniforme"]["predits"]
    pixels = resultats["Pixels bruts"]["predits"]
    divergences = np.flatnonzero((lbp != reels) & (pixels == reels))
    indices = (int(divergences[0]),) if divergences.size else ()
    indices += tuple(i for i in (0, 1, 2, 3, 4, 5) if i not in indices)
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.7), layout="constrained")
    for axe, i in zip(axes, indices):
        axe.imshow(images_test[i], cmap="gray", interpolation="nearest", vmin=0, vmax=16)
        axe.set_title(f"Réel : {reels[i]}\nLBP : {lbp[i]} · Pixels : {pixels[i]}", fontsize=9)
        axe.axis("off")
    fig.savefig(dossier / "02_predictions_test.png", dpi=165)
    plt.close(fig)


def executer(dossier):
    np.set_printoptions(precision=2, suppress=True)
    for nom, valeur in exercices().items():
        print(f"{nom} :\n{valeur}")
    images_test, reels, nombre_train, resultats = classification()
    print(f"Apprentissage : {nombre_train} — Test : {len(reels)}")
    for nom, item in resultats.items():
        erreurs = item["matrice"].sum(axis=1) - item["matrice"].diagonal()
        print(f"\n{nom} ({item['dimension']} variables) : {item['exactitude']:.2%}")
        print(item["rapport"])
        print("Erreurs par classe réelle :", erreurs)
        print(item["matrice"])
    figures(dossier, images_test, reels, resultats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", type=Path, default=Path(__file__).resolve().parent / "resultats")
    executer(parser.parse_args().sortie)
