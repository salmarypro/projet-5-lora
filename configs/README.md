# Configurations des expériences

Un fichier YAML par expérience, nommé `<phase>_<description>.yaml`
(exemple : `train_r8_s500.yaml`). Chaque entraînement est relancé uniquement à partir
de son fichier de configuration, ce qui garantit la reproductibilité.

Paramètres attendus : modèle de base, rang, alpha, nombre d'étapes, learning rate,
taille de batch, résolution, seed, chemins des données.

Plan des expériences :

| Étape | Variable | Valeurs | Valeurs fixes |
|---|---|---|---|
| A | Rang | 4, 8, 16, 32 | 500 étapes |
| B | Étapes | 250, 500, 1000, 2000 | meilleur rang de l'étape A |
