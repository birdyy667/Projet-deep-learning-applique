import numpy as np

from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from commun import tp, GRAINE, ecrire_resultats
from pompes_donnees import (
    decouper_skab,
    calculer_statistiques,
    preparer_partie,
)
from pompes_alertes import choisir_seuil


def aplatir(X):
    """Transforme les fenêtres 32 x 8 en vecteurs de 256 valeurs."""

    return X.reshape(len(X), -1)


def entrainer_pca(X_train, variance=0.9):

    modele = PCA(
        n_components=variance,
        random_state=GRAINE,
    )

    modele.fit(aplatir(X_train))

    return modele


def entrainer_isolation(X_train, arbres=200):

    modele = IsolationForest(
        n_estimators=arbres,
        random_state=GRAINE,
        n_jobs=-1,
    )

    modele.fit(aplatir(X_train))

    return modele


def calculer_scores(modele, methode, donnees):
    """Produit un score par fenêtre et par expérience."""

    scores = {}

    for nom, experience in donnees.items():

        X = aplatir(experience["X"])

        if methode == "PCA":

            reconstruction = modele.inverse_transform(
                modele.transform(X)
            )

            score = ((X - reconstruction) ** 2).mean(axis=1)

        else:

            # Inversion du signe : un score élevé doit
            # correspondre à une anomalie plus probable.
            score = -modele.score_samples(X)

        scores[nom] = score

    return scores


def main():

    skab = tp.charger_skab()

    parties = decouper_skab(skab)

    statistiques = calculer_statistiques(parties)

    train = preparer_partie(
        parties["train"], statistiques
    )

    validation = preparer_partie(
        parties["val"], statistiques
    )

    X_train = train["anomaly-free/anomaly-free"]["X"]

    configurations = [
        ("PCA", 0.80),
        ("PCA", 0.90),
        ("PCA", 0.95),
        ("Isolation Forest", 100),
        ("Isolation Forest", 200),
        ("Isolation Forest", 300),
    ]

    resultats = []
    meilleurs = {}

    for methode, parametre in configurations:

        print(f"Évaluation : {methode}, {parametre}")

        if methode == "PCA":
            modele = entrainer_pca(X_train, parametre)
        else:
            modele = entrainer_isolation(X_train, parametre)

        scores = calculer_scores(
            modele, methode, validation
        )

        bilan = choisir_seuil(
            scores,
            validation,
            parties["val"],
        )

        ligne = {
            "Méthode": methode,
            "Paramètre": parametre,
            "Seuil": bilan["seuil"],
            "Anomalies à temps": bilan["a_temps"],
            "Anomalies tardives": bilan["tardives"],
            "Anomalies manquées": bilan["manquees"],
            "Fausses alertes": bilan["fausses_alertes"],
            "Fausses alertes/h": round(
                bilan["fausses_alertes_par_heure"], 4
            ),
            "Coût mensuel (€)": round(
                bilan["cout_mensuel"], 2
            ),
        }

        resultats.append(ligne)

        if (
            methode not in meilleurs
            or bilan["cout_mensuel"]
            < meilleurs[methode]["bilan"]["cout_mensuel"]
        ):

            meilleurs[methode] = {
                "parametre": parametre,
                "bilan": bilan,
                "scores": {},
            }

            # Conservation des scores de validation.
            for nom, valeurs in scores.items():
                meilleurs[methode]["scores"][nom] = (
                    valeurs.tolist()
                )

        print(
            f"Coût mensuel : "
            f"{bilan['cout_mensuel']:.2f} €"
        )

    choix = min(
        meilleurs,
        key=lambda methode:
            meilleurs[methode]["bilan"]["cout_mensuel"],
    )

    chemin = ecrire_resultats(
        "pompes_classiques",
        {
            "Comparaison sur la validation": resultats,
            "Référence retenue": choix,
        },
        {
            "comparaison": resultats,
            "meilleurs": meilleurs,
            "reference_retenue": choix,
        },
    )

    print("Référence retenue :", choix)
    print("Résultats :", chemin)


if __name__ == "__main__":
    main()
