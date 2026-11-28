# OTTO - Multi-Objective Recommender System

Compétition Kaggle (late submission) : prédire, pour chaque session, les 20
produits les plus probables pour les clics, les ajouts au panier et les
commandes. Métrique : Recall@20 pondéré (0,10 clics + 0,30 paniers + 0,60 commandes).

## Données
- train.jsonl : 12,9 M de sessions, 216,7 M d'événements (31 juillet - 28 août 2022)
- test.jsonl : 1,67 M de sessions tronquées (28 août - 4 septembre 2022)

## Validation locale
Le test n'a pas de labels. Les sessions qui commencent dans la dernière semaine du
train servent de pseudo-test : on coupe chaque session au hasard et on retrouve la
suite. Les modèles n'apprennent que sur les sessions antérieures à cette semaine.
Le score local est un ordre de grandeur, pas le score officiel.

## Modèles comparés
1. Produits populaires
2. Session + populaires
3. Co-visitation (200 000 sessions)
4. Co-visitation (2 000 000 sessions)
5. Co-visitation + type d'événement + bonus pour les produits de la session
6. + table panier -> commande
7. Item2Vec
8. Hybride (poids choisis sur la validation)

## Résultats
Voir results/results.md (tableau de comparaison, scores locaux et score Kaggle).

## Fichiers
- notebooks : otto-recommender.ipynb
- results/results.csv : scores de validation de chaque modèle