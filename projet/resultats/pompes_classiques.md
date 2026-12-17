## Comparaison sur la validation

| Méthode | Paramètre | Seuil | Anomalies à temps | Anomalies tardives | Anomalies manquées | Fausses alertes | Fausses alertes/h | Coût mensuel (€) |
|---|---|---|---|---|---|---|---|---|
| PCA | 0.8 | 341.5412902832031 | 1 | 0 | 16 | 0 | 0.0 | 18882.35 |
| PCA | 0.9 | 303.14447021484375 | 1 | 0 | 16 | 0 | 0.0 | 18882.35 |
| PCA | 0.95 | 226.2008056640625 | 1 | 0 | 16 | 0 | 0.0 | 18882.35 |
| Isolation Forest | 100 | 0.7069422391496878 | 0 | 0 | 17 | 0 | 0.0 | 20000.0 |
| Isolation Forest | 200 | 0.7015103938887258 | 1 | 0 | 16 | 0 | 0.0 | 18882.35 |
| Isolation Forest | 300 | 0.6970982480972487 | 0 | 0 | 17 | 0 | 0.0 | 20000.0 |

## Référence retenue

PCA

