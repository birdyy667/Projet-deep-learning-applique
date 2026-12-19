import numpy as np

from commun import COUTS_POMPES


def duree_secondes(debut, fin):
    """Calcule une durée à partir des timestamps réels."""

    return float((fin - debut) / np.timedelta64(1, "s"))


def debuts_sequences(masque):
    """Repère les débuts des séquences consécutives de True."""

    masque = np.asarray(masque, dtype=bool)

    precedent = np.concatenate(([False], masque[:-1]))

    return np.flatnonzero(masque & ~precedent)


def evaluer_experience(df, dates_fin, scores, seuil):
    """Évalue les alertes sur une expérience entière."""

    df = df.sort_values("datetime").reset_index(drop=True)

    dates = df["datetime"].to_numpy()
    anomalies = df["anomaly"].to_numpy(dtype=bool)

    dates_fin = np.asarray(dates_fin)
    scores = np.asarray(scores)

    assert len(scores) == len(dates_fin)

    # Une succession de fenêtres anormales ne déclenche
    # qu'une seule alerte au début de la séquence.
    alertes = dates_fin[debuts_sequences(scores >= seuil)]

    debuts = debuts_sequences(anomalies)
    fins = np.flatnonzero(
        anomalies & ~np.concatenate((anomalies[1:], [False]))
    )

    a_temps = 0
    tardives = 0
    manquees = 0
    delais = []

    for debut, fin in zip(debuts, fins):

        debut_anomalie = dates[debut]
        fin_anomalie = dates[fin]

        # Recherche de la première alerte pendant l'anomalie.
        candidates = alertes[
            (alertes >= debut_anomalie)
            & (alertes <= fin_anomalie)
        ]

        if len(candidates) == 0:
            manquees += 1
            continue

        delai = duree_secondes(
            debut_anomalie, candidates[0]
        )

        delais.append(delai)

        if delai < COUTS_POMPES["delai_max_s"]:
            a_temps += 1
        else:
            tardives += 1

    # Une alerte déclenchée pendant une période normale
    # constitue une fausse alerte.
    fausses_alertes = 0

    for alerte in alertes:

        indice = np.searchsorted(
            dates, alerte, side="right"
        ) - 1

        if indice >= 0 and not anomalies[indice]:
            fausses_alertes += 1

    # Durée normale observée après la première fenêtre.
    intervalles = np.diff(dates) / np.timedelta64(1, "s")

    masque_normal = (
        ~anomalies[:-1]
        & ~anomalies[1:]
        & (dates[:-1] >= dates_fin[0])
    )

    heures_normales = float(
        intervalles[masque_normal].sum() / 3600
    )

    return {
        "anomalies": len(debuts),
        "a_temps": a_temps,
        "tardives": tardives,
        "manquees": manquees,
        "fausses_alertes": fausses_alertes,
        "heures_normales": heures_normales,
        "delais": delais,
    }


def evaluer_seuil(scores, donnees, experiences, seuil):
    """Agrège les résultats de plusieurs expériences."""

    bilan = {
        "anomalies": 0,
        "a_temps": 0,
        "tardives": 0,
        "manquees": 0,
        "fausses_alertes": 0,
        "heures_normales": 0.0,
    }

    details = []

    for nom, df in experiences:

        resultat = evaluer_experience(
            df,
            donnees[nom]["dates_fin"],
            scores[nom],
            seuil,
        )

        for cle in bilan:
            bilan[cle] += resultat[cle]

        details.append({
            "experience": nom,
            **resultat,
        })

    if bilan["anomalies"] == 0:
        raise ValueError("Aucune anomalie à évaluer.")

    if bilan["heures_normales"] == 0:
        raise ValueError("Aucune durée normale observable.")

    taux_manque = (
        bilan["manquees"] + bilan["tardives"]
    ) / bilan["anomalies"]

    fausses_par_heure = (
        bilan["fausses_alertes"]
        / bilan["heures_normales"]
    )

    cout = COUTS_POMPES

    cout_mensuel = (
        cout["anomalies_par_mois"]
        * (
            taux_manque * cout["panne"]
            + (1 - taux_manque) * cout["intervention"]
        )
        + cout["heures_par_mois"]
        * fausses_par_heure
        * cout["fausse_alerte"]
    )

    bilan["seuil"] = float(seuil)
    bilan["fausses_alertes_par_heure"] = fausses_par_heure
    bilan["cout_mensuel"] = cout_mensuel
    bilan["details"] = details

    return bilan


def choisir_seuil(scores, donnees, experiences):
    """Recherche le seuil le moins coûteux sur la validation."""

    tous_scores = np.concatenate(list(scores.values()))

    # Balayage de 101 quantiles des scores de validation.
    seuils = np.unique(
        np.quantile(tous_scores, np.linspace(0, 1, 101))
    )

    # Inclut la stratégie qui ne déclenche aucune alerte.
    seuils = np.append(
        seuils,
        np.nextafter(float(tous_scores.max()), np.inf),
    )

    meilleur = None

    for seuil in seuils:

        bilan = evaluer_seuil(
            scores, donnees, experiences, seuil
        )

        if (
            meilleur is None
            or bilan["cout_mensuel"] < meilleur["cout_mensuel"]
        ):
            meilleur = bilan

    return meilleur
