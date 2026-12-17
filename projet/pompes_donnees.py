import numpy as np

from commun import tp, ecrire_resultats


# Paramètres repris de l'étape 9 du TD 3.
TAILLE_FENETRE = 32
PAS_FENETRE = 4


def decouper_skab(skab):
    """Répartit les expériences entières entre train, val et test."""

    parties = {
        "train": [],
        "val": [],
        "test": [],
    }

    # L'apprentissage utilise exclusivement le fonctionnement normal.
    parties["train"].append(
        ("anomaly-free/anomaly-free", skab["anomaly-free"])
    )

    # Chaque groupe est partagé en deux sans couper les expériences.
    for groupe in ("valve1", "valve2", "other"):
        experiences = skab[groupe]
        milieu = len(experiences) // 2

        for i, df in enumerate(experiences):

            # Les fichiers valve1 et valve2 commencent à 0,
            # tandis que les fichiers other commencent à 1.
            numero = i + 1 if groupe == "other" else i
            nom = f"{groupe}/{numero}"

            if i < milieu:
                parties["val"].append((nom, df))
            else:
                parties["test"].append((nom, df))

    # Vérification : aucune expérience ne figure dans deux parties.
    noms = []

    for experiences in parties.values():
        for nom, df in experiences:
            noms.append(nom)

    assert len(noms) == len(set(noms))

    total = 1

    for groupe in ("valve1", "valve2", "other"):
        total += len(skab[groupe])

    assert len(noms) == total

    return parties


def sauvegarder_decoupage(parties):
    """Enregistre le découpage pour garantir sa reproductibilité."""

    lignes = []

    for partie, experiences in parties.items():
        for nom, df in experiences:
            lignes.append({
                "Partie": partie,
                "Expérience": nom,
                "Nombre de mesures": len(df),
            })

    justification = (
        "L'entraînement utilise exclusivement l'enregistrement "
        "sans anomalie. La validation et le test contiennent "
        "des expériences entières et disjointes, réparties "
        "équitablement entre les trois groupes. L'ordre des "
        "mesures est conservé dans chaque expérience. "
        "Le test est réservé à l'évaluation finale."
    )

    return ecrire_resultats(
        "pompes_decoupage",
        {
            "Justification": justification,
            "Répartition": lignes,
        },
        {"experiences": lignes},
    )


def calculer_statistiques(parties):
    """Calcule les statistiques uniquement sur l'entraînement."""

    valeurs = []

    for nom, df in parties["train"]:
        valeurs.append(
            df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
        )

    valeurs = np.concatenate(valeurs, axis=0)

    moyenne = valeurs.mean(axis=0)
    ecart_type = valeurs.std(axis=0)

    # Évite une division par zéro pour un capteur constant.
    ecart_type = np.maximum(ecart_type, 1e-8)

    return moyenne, ecart_type


def normaliser(df, statistiques):
    """Applique les statistiques de l'entraînement."""

    moyenne, ecart_type = statistiques

    valeurs = df[tp.SKAB_CAPTEURS].to_numpy(
        dtype=np.float32
    )

    return (valeurs - moyenne) / ecart_type


def preparer_experience(
    df,
    statistiques,
    taille=TAILLE_FENETRE,
    pas=PAS_FENETRE,
):
    """Construit les fenêtres causales d'une expérience."""

    # Conservation de l'ordre chronologique des mesures.
    df = df.sort_values("datetime").reset_index(drop=True)

    valeurs = normaliser(df, statistiques)

    dates = df["datetime"].to_numpy()

    fenetres = []
    dates_fin = []

    for debut in range(0, len(df) - taille + 1, pas):
        fin = debut + taille

        fenetres.append(valeurs[debut:fin])

        # Une prédiction n'est disponible qu'à la fin
        # de la fenêtre : elle ne peut pas voir le futur.
        dates_fin.append(dates[fin - 1])

    return {
        "X": np.asarray(
            fenetres, dtype=np.float32
        ).reshape(-1, taille, len(tp.SKAB_CAPTEURS)),
        "dates_fin": np.asarray(dates_fin),
    }


def preparer_partie(experiences, statistiques):
    """Prépare chaque expérience indépendamment."""

    resultat = {}

    for nom, df in experiences:
        resultat[nom] = preparer_experience(
            df, statistiques
        )

    return resultat


def verifier_preparation(parties, statistiques):
    """Vérifie la normalisation et la causalité."""

    moyenne, ecart_type = statistiques

    df_train = parties["train"][0][1]
    valeurs = df_train[tp.SKAB_CAPTEURS].to_numpy(
        dtype=np.float32
    )

    # Les statistiques doivent correspondre au train seul.
    np.testing.assert_allclose(
        moyenne,
        valeurs.mean(axis=0),
    )

    np.testing.assert_allclose(
        ecart_type,
        np.maximum(valeurs.std(axis=0), 1e-8),
    )

    # Modifier artificiellement la validation ne doit pas
    # changer les statistiques d'entraînement.
    parties_modifiees = {
        "train": parties["train"],
        "val": [],
        "test": parties["test"],
    }

    for nom, df in parties["val"]:
        copie = df.copy()

        copie[tp.SKAB_CAPTEURS] = (
            copie[tp.SKAB_CAPTEURS] + 1000
        )

        parties_modifiees["val"].append((nom, copie))

    moyenne_bis, ecart_type_bis = (
        calculer_statistiques(parties_modifiees)
    )

    np.testing.assert_allclose(moyenne, moyenne_bis)
    np.testing.assert_allclose(ecart_type, ecart_type_bis)

    # Vérification de la première fenêtre causale.
    df = df_train.sort_values("datetime")
    resultat = preparer_experience(df, statistiques)

    attendu = normaliser(df, statistiques)

    np.testing.assert_allclose(
        resultat["X"][0],
        attendu[:TAILLE_FENETRE],
    )

    assert (
        resultat["dates_fin"][0]
        == df["datetime"].to_numpy()[TAILLE_FENETRE - 1]
    )

    print("Vérifications réussies : aucune fuite détectée "
          "dans les contrôles de préparation.")


def main():
    skab = tp.charger_skab()

    parties = decouper_skab(skab)
    sauvegarder_decoupage(parties)

    statistiques = calculer_statistiques(parties)

    verifier_preparation(parties, statistiques)

    # Pas de préparation du test avant le passage final.
    for partie in ("train", "val"):
        donnees = preparer_partie(
            parties[partie], statistiques
        )

        total = 0

        for experience in donnees.values():
            total += len(experience["X"])

        print(
            f"{partie} : "
            f"{len(donnees)} expérience(s), "
            f"{total} fenêtres"
        )

    print(
        f"test : {len(parties['test'])} expériences "
        "réservées à l'évaluation finale."
    )


if __name__ == "__main__":
    main()
