
"""Maintenance des pompes : détection d'anomalies sur SKAB."""

from commun import tp, ecrire_resultats


def decrire_skab(skab):
    """Décrit les groupes et les expériences du jeu SKAB."""

    groupes = []
    description = []

    for groupe, experiences in skab.items():

        # Le groupe normal contient un seul DataFrame.
        # On le place dans une liste pour traiter tous les groupes pareil.
        if groupe == "anomaly-free":
            experiences = [experiences]

        groupes.append({
            "Groupe": groupe,
            "Nombre d'expériences": len(experiences),
        })

        for i, df in enumerate(experiences):

            # Durée réelle entre la première et la dernière mesure.
            duree = (
                df["datetime"].max() - df["datetime"].min()
            ).total_seconds()

            # Les mesures physiques utilisées pour surveiller la pompe.
            capteurs = []
            for colonne in tp.SKAB_CAPTEURS:
                if colonne in df.columns:
                    capteurs.append(colonne)

            # Les annotations valent 0 (normal) ou 1 (anomalie).
            if "anomaly" in df.columns:
                anomalies = float(df["anomaly"].mean() * 100)
            elif groupe == "anomaly-free":
                anomalies = 0.0
            else:
                raise ValueError(f"Annotations absentes : {groupe}/{i}")

            description.append({
                "Groupe": groupe,
                "Expérience": i + 1,
                "Nombre de mesures": len(df),
                "Durée (s)": round(duree, 2),
                "Nombre de capteurs": len(capteurs),
                "Anomalies (%)": round(anomalies, 2),
            })

    return groupes, description


def main():
    skab = tp.charger_skab()

    groupes, description = decrire_skab(skab)

    chemin = ecrire_resultats(
        "pompes_description",
        {
            "Répartition des expériences": groupes,
            "Capteurs": ", ".join(tp.SKAB_CAPTEURS),
            "Description des expériences": description,
        },
        {
            "groupes": groupes,
            "capteurs": tp.SKAB_CAPTEURS,
            "experiences": description,
        },
    )

    print("Description de SKAB terminée.")
    print("Nombre total d'expériences :", len(description))
    print("Résultats enregistrés dans :", chemin)


if __name__ == "__main__":
    main()
