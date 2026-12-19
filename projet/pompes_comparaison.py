
"""Comparaison des détecteurs d'anomalies sur la validation SKAB."""

import json
import numpy as np

from commun import tp, RESULTATS, ecrire_resultats
from pompes_donnees import (
    decouper_skab,
    calculer_statistiques,
    preparer_partie,
)
from pompes_alertes import choisir_seuil


def lire_json(nom):
    """Charge un fichier de résultats existant."""

    chemin = RESULTATS / nom

    with chemin.open(encoding="utf-8") as fichier:
        return json.load(fichier)


def verifier_scores(scores, donnees):
    """Vérifie que les scores correspondent aux fenêtres attendues."""

    if set(scores) != set(donnees):
        raise ValueError(
            "Les expériences ne correspondent pas à la validation."
        )

    for nom, valeurs in scores.items():

        valeurs = np.asarray(valeurs, dtype=float)

        if valeurs.shape != (len(donnees[nom]["X"]),):
            raise ValueError(
                f"Nombre de scores incorrect : {nom}"
            )

        if not np.isfinite(valeurs).all():
            raise ValueError(
                f"Scores non finis : {nom}"
            )


def ligne_comparaison(methode, bilan):
    """Construit une ligne du tableau global."""

    return {
        "Méthode": methode,
        "Seuil": round(bilan["seuil"], 6),
        "Anomalies": bilan["anomalies"],
        "À temps": bilan["a_temps"],
        "Tardives": bilan["tardives"],
        "Manquées": bilan["manquees"],
        "Fausses alertes": bilan["fausses_alertes"],
        "Fausses alertes/h": round(
            bilan["fausses_alertes_par_heure"], 4
        ),
        "Coût mensuel (€)": round(
            bilan["cout_mensuel"], 2
        ),
    }


def lignes_experiences(methode, bilan):
    """Construit le bilan détaillé par expérience."""

    lignes = []

    for detail in bilan["details"]:

        heures = detail["heures_normales"]

        if heures > 0:
            frequence = round(
                detail["fausses_alertes"] / heures, 4
            )
        else:
            frequence = "N/A"

        if detail["delais"]:
            delai = round(detail["delais"][0], 2)
        else:
            delai = "Non détectée"

        lignes.append({
            "Méthode": methode,
            "Expérience": detail["experience"],
            "Anomalies": detail["anomalies"],
            "À temps": detail["a_temps"],
            "Tardives": detail["tardives"],
            "Manquées": detail["manquees"],
            "Fausses alertes": detail["fausses_alertes"],
            "Fausses alertes/h": frequence,
            "Premier délai (s)": delai,
        })

    return lignes


def main():

    skab = tp.charger_skab()

    parties = decouper_skab(skab)

    statistiques = calculer_statistiques(parties)

    validation = preparer_partie(
        parties["val"], statistiques
    )

    classiques = lire_json("pompes_classiques.json")

    reference = classiques["reference_retenue"]

    methodes = {}

    # Reprise des scores sauvegardés au ticket #4.
    for methode, resultat in classiques["meilleurs"].items():

        methodes[methode] = resultat["scores"]

    # L'autoencodeur est ajouté uniquement si ses scores existent.
    chemin_ae = RESULTATS / "pompes_autoencodeur.json"

    if chemin_ae.exists():

        autoencodeur = lire_json(
            "pompes_autoencodeur.json"
        )

        methodes["Autoencodeur"] = autoencodeur["scores"]

        statut = "Comparaison complète."

    else:

        statut = (
            "Comparaison provisoire : "
            "autoencodeur en attente."
        )

    comparaison = []
    details = []
    bilans = {}

    # Toutes les méthodes utilisent la même validation
    # et la même fonction de choix du seuil.
    for methode, scores in methodes.items():

        verifier_scores(scores, validation)

        bilan = choisir_seuil(
            scores,
            validation,
            parties["val"],
        )

        bilans[methode] = bilan

        comparaison.append(
            ligne_comparaison(methode, bilan)
        )

        details.extend(
            lignes_experiences(methode, bilan)
        )

    # La référence classique a déjà été choisie au ticket #4.
    economie = None

    if "Autoencodeur" in bilans:

        cout_ref = bilans[reference]["cout_mensuel"]
        cout_ae = bilans["Autoencodeur"]["cout_mensuel"]

        economie = cout_ref - cout_ae

        statut += (
            f" Économie de l'autoencodeur par rapport "
            f"à la référence : {economie:.2f} €/mois."
        )

    chemin = ecrire_resultats(
        "pompes_comparaison",
        {
            "Statut": statut,
            "Référence classique": reference,
            "Comparaison sur la validation": comparaison,
            "Bilan par expérience": details,
        },
        {
            "statut": statut,
            "reference": reference,
            "comparaison_complete": "Autoencodeur" in bilans,
            "economie_autoencodeur": economie,
            "bilans": bilans,
            "details": details,
        },
    )

    print(statut)
    print("Résultats :", chemin)


if __name__ == "__main__":
    main()
