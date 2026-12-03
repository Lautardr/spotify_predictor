# Spotify Predictor

Prédire le nombre de semaines qu'un titre passe dans le **Billboard Hot 100** à partir de ses caractéristiques audio Spotify.
Projet de data mining, Bachelor IA ECE, mené selon la méthode **CRISP-DM**.

## Dataset

- **Source :** [Billboard Hot 100 & Spotify Audio Features (Kaggle)](https://www.kaggle.com/datasets/luthfimuthathohirin/billboard-hot-100-spotify-audio-features)
- **Origine des données :** classements Billboard Hot 100 et caractéristiques audio Spotify compilés par Sean Miller (data.world), republiés par [TidyTuesday (septembre 2021)](https://rfordatascience.github.io/tidytuesday/data/2021/2021-09-14/readme.html). La version Kaggle y ajoute 3 000 lignes artificielles après mai 2021 et des colonnes générées automatiquement, retirées dans le notebook.
- **Période réelle utilisée :** août 1958 à mai 2021
- **Taille finale :** 29 383 titres (une ligne par chanson), 68 variables explicatives
- **Variable cible :** `weeks_on_chart`, le nombre de semaines dans le classement (médiane 10, moyenne 11,2). C'est une **régression**.

## Démarche

1. **Exploration** : structure, valeurs manquantes, distribution de la cible.
2. **Nettoyage**
   - suppression de **3 000 lignes artificielles** : faux identifiants Spotify, dates après mai 2021 qui ne tombent pas un samedi, titres « (Version N) » ;
   - suppression des **doublons**, avec une seule ligne par chanson pour éviter qu'un titre soit à la fois dans le train et le test ;
   - suppression des colonnes qui **trahissent la cible** (`last_week`, `peak_position`, `hit_longevity_profile`, popularité Spotify actuelle, etc.) ;
   - **valeurs manquantes** : indicateur `audio_missing`, puis imputation par la médiane calculée sur le train uniquement ;
   - **encodage** : genres Spotify en colonnes 0/1 (50 plus fréquents), date d'entrée transformée en année.
3. **Split 70/30** aléatoire (`random_state=42`).
4. **Modélisation** : référence naïve, régression linéaire, arbres de décision, Random Forest (hyperparamètres choisis par validation croisée).
5. **Test temporel** : entraînement sur les titres jusqu'en 2015, test sur 2016 à mai 2021.
6. **Conclusion métier** : traduction des résultats pour un label musical.

## Résultats (jeu de test, split 70/30)

| Modèle | MAE test (semaines) | R² test | Gain MAE vs référence |
|---|---|---|---|
| **Random Forest** | **5,38** | **0,23** | **+15 %** |
| Arbre de décision optimisé | 5,55 | 0,19 | +13 % |
| Régression linéaire | 5,70 | 0,16 | +10 % |
| Référence (médiane) | 6,36 | -0,02 | 0 % |
| Arbre sans limite de profondeur | 7,31 | -0,61 | -15 % |

**Modèle retenu : Random Forest** (200 arbres, `min_samples_leaf=5`, `max_features=1.0`). On se trompe en moyenne de **±5,4 semaines**, contre ±6,4 sans modèle.

## Principaux enseignements et limites

- L'**année d'entrée** est la variable la plus importante. Les caractéristiques audio n'expliquent qu'une petite partie du succès (R² de 0,23 au mieux).
- Le modèle **ramène ses prédictions vers le milieu** : bon pour les titres « moyens » (±3 semaines), mais il surestime les titres très courts et sous-estime fortement les gros succès.
- **Test temporel :** appris sur les titres d'avant 2015, le modèle fait **moins bien que la médiane** sur 2016-2021 (MAE de 9,7 contre 9,0), car l'ère du streaming a changé la durée de vie des titres. Le score du split aléatoire est donc optimiste.
- Environ **18 % des titres n'ont pas de données audio**, et les genres sont attribués automatiquement au niveau de l'artiste.
- Les **99 titres encore classés** la dernière semaine des données (29 mai 2021) ont une carrière tronquée.

## Installation et exécution

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

Ouvrir ensuite `projet_data.ipynb` et exécuter toutes les cellules dans l'ordre (environ 2 minutes).

## Structure du dépôt

```
data.csv            # jeu de données Kaggle (brut, non modifié)
projet_data.ipynb   # notebook complet : exploration, nettoyage, modélisation, conclusion
README.md           # ce fichier
```

## Auteurs

Auteurs : 
@Lautardr Romain Lautard
@GregoireMoncet GregoireMoncet
@TomGlv TomGlv
