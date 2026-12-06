# MM-CTR Challenge — MicroLens_1M_x2

Projet de prédiction du taux de clic (CTR) par Deep Learning, en deux étapes complémentaires :
apprentissage de représentations multimodales des articles (**Task 1**), puis prédiction du clic à
partir de l'article cible et de l'historique de l'utilisateur (**Task 2**).

## 1. Présentation du projet

Le projet est réalisé dans le cadre du MM-CTR Challenge (WWW 2025 EReL@MIR, plateforme Codabench),
sur le dataset **MicroLens_1M_x2**. L'objectif est d'estimer la probabilité qu'un utilisateur
clique sur un article qui lui est présenté.

La décision de cliquer peut dépendre du contenu de l'article, de ses caractéristiques visuelles,
de ses informations descriptives et de l'historique des interactions de l'utilisateur.

La solution est organisée en deux notebooks exécutés successivement :

| Étape | Notebook | Objectif |
|---|---|---|
| Task 1 | [`task1_embeddings/mmctr-x2-final-task1.ipynb`](task1_embeddings/mmctr-x2-final-task1.ipynb) | Construire des représentations compactes des articles à partir de plusieurs sources d'information. |
| Task 2 | [`task2_ctr_model/mmctr-x2-final-task2.ipynb`](task2_ctr_model/mmctr-x2-final-task2.ipynb) | Exploiter ces représentations et les historiques pour prédire la probabilité de clic. |

> **Principe essentiel :** Task 1 ne prédit pas le clic. Elle produit les embeddings des articles.
> Task 2 charge ces embeddings pour entraîner un modèle de prédiction CTR. Les deux tâches sont
> séparées et successives, et non entraînées conjointement.

## 2. Dataset

Données issues de la version **MicroLens_1M_x2** (téléchargées depuis
[ModelScope](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2)).

| Jeu de données | Nombre d'interactions |
|---|---|
| Entraînement (`train.parquet`) | 6 155 540 |
| Validation (`valid.parquet`) | 340 220 |
| Test (`test_unlabeled.parquet`) | 343 025 |
| Articles (`item_info.parquet`) | 91 718 lignes, padding inclus |

| Fichier | Utilisation dans le pipeline |
|---|---|
| `train.parquet` | Interactions d'entraînement du modèle de Task 2. Fournit aussi les historiques exploités pour les informations collaboratives de Task 1. |
| `valid.parquet` | Évaluation du modèle pendant l'entraînement et comparaison des expériences. |
| `test_unlabeled.parquet` | Données de test sans labels, destinées à l'inférence finale. |
| `item_info.parquet` | Informations associées aux articles (identifiants, tags, embeddings d'origine). |
| `item_raw_feature.parquet` | Caractéristiques brutes des articles : titres, représentations textuelles BERT et visuelles CLIP-RN50 fournies avec les données. |

## 3. Architecture globale

Le fichier `item_info_task1_x2.parquet` est l'artefact de transfert entre les deux notebooks.

```mermaid
flowchart TD
    A[MicroLens_1M_x2] --> B[Task 1 - MMCTR-X2-Final-Task1]

    subgraph T1[Task 1 - Représentation des articles]
      C[item_info.parquet]
      D[item_raw_feature.parquet]
      E[train.parquet - historiques]
      C --> F[Informations et tags des articles]
      D --> G[Embeddings textuels BERT]
      D --> H[Embeddings visuels CLIP RN50]
      E --> I[Informations collaboratives issues des historiques]
      F --> J[Fusion des modalités]
      G --> J
      H --> J
      I --> J
      J --> K[PCA - réduction à 128 dimensions]
      K --> L[item_info_task1_x2.parquet]
    end

    B --> T1
    L --> M[Task 2 - MMCTR-X2-Final-Task2]

    subgraph T2[Task 2 - Prédiction du CTR]
      N[train.parquet]
      O[valid.parquet]
      P[test_unlabeled.parquet]
      Q[Préparation des historiques et des caractéristiques]
      R[Embeddings des articles + article cible + historique + contexte]
      S[GRU]
      T[Target Attention]
      U[MLP]
      V[Sigmoid - probabilité de clic]
      N --> Q
      O --> Q
      P --> Q
      Q --> R
      R --> S
      S --> T
      T --> U
      U --> V
    end

    M --> Q
    L -. embeddings réutilisés .-> R
```

**Comment les deux tâches sont-elles liées ?**

1. Task 1 rassemble les informations disponibles sur les articles : contenu textuel, caractéristiques
   visuelles, tags et informations collaboratives issues des historiques.
2. Les modalités sont fusionnées puis réduites avec la PCA pour obtenir un embedding de 128
   dimensions par article.
3. Les représentations sont enregistrées dans `item_info_task1_x2.parquet`.
4. Task 2 charge ce fichier et associe les embeddings aux articles de l'historique et à l'article cible.
5. Le modèle de Task 2 utilise ces représentations, l'historique et les informations contextuelles
   pour estimer la probabilité de clic.

## 4. Task 1 — Représentation multimodale des articles

**Objectif :** construire une représentation vectorielle compacte et informative pour chaque
article, en combinant différentes sources de caractéristiques.

**Sources exploitées**

- **BERT** : représentation du contenu textuel (embeddings fournis dans `item_raw_feature.parquet`).
- **CLIP RN50** : représentation des caractéristiques visuelles (embeddings fournis).
- **Tags et informations descriptives** : informations complémentaires sur les articles.
- **Informations collaboratives** : signaux extraits des historiques d'interactions, sans utiliser
  les labels de clic pour construire les embeddings.

**Traitement**

1. Chargement des informations des articles et des caractéristiques brutes.
2. Récupération des différentes modalités disponibles.
3. Fusion des représentations textuelles, visuelles, descriptives et collaboratives.
4. Application de la PCA pour réduire la représentation finale à 128 dimensions.
5. Conservation de la ligne de padding (`item_id = 0`) comme vecteur nul.
6. Export des représentations dans un fichier Parquet.

**Résultat :** `item_info_task1_x2.parquet`, matrice de dimension 91 718 × 128 (padding inclus).
La PCA réduit la dimension des caractéristiques fusionnées ; elle ne réalise pas la prédiction du CTR.

## 5. Task 2 — Prédiction du taux de clic

**Objectif :** prédire si une interaction correspond à un clic ou à un non-clic, à partir de l'article
cible, de l'historique de l'utilisateur et des représentations produites par Task 1.

**Préparation des données**

- Lecture de l'historique des articles à partir de `hist_seq`.
- Conversion des identifiants d'articles en indices correspondant aux lignes des embeddings de Task 1.
- Conservation des 64 derniers éléments de l'historique, avec padding pour obtenir une longueur fixe.
- Préparation de l'article cible, de `likes_level` et `views_level`, et des labels d'entraînement
  et de validation.

**Architecture expérimentale : GRU + Target Attention + MLP**

| Composant | Rôle |
|---|---|
| Embeddings des articles | Représenter l'article cible et les articles de l'historique à partir des vecteurs de Task 1. |
| GRU | Traiter la séquence de l'historique en tenant compte de l'ordre des interactions. |
| Target Attention | Pondérer les éléments de l'historique selon leur pertinence par rapport à l'article cible. |
| MLP | Combiner les représentations et apprendre les relations non linéaires utiles à la prédiction. |
| Sigmoid | Transformer la sortie du réseau en une probabilité comprise entre 0 et 1. |

## 6. Résultats expérimentaux

AUC mesurées sur le **jeu de validation x2** (340 220 lignes).

| Modèle | AUC validation |
|---|---|
| Baseline DIN | 0,760157 |
| GRU + Target Attention — expérience 1 (avec embedding `user_id`) | 0,777601 |
| Transformer + DCN — expérience 2 | 0,759862 |
| GRU + Target Attention **sans** `user_id` | [à compléter] |

**Évolution de l'AUC — GRU + Target Attention (expérience 1)**

| Époque | AUC validation |
|---|---|
| 1 | 0,757703 |
| 2 | 0,770079 |
| 3 | 0,775250 |
| 4 | **0,777601** |
| 5 | 0,776456 |
| 6 | 0,773044 |

La meilleure AUC est atteinte à l'époque 4. La baisse aux époques suivantes peut indiquer un début
de surapprentissage : le meilleur checkpoint est donc celui de l'époque 4.

**Interprétation**

- GRU + Target Attention obtient la meilleure AUC de validation parmi les expériences comparées.
- Target Attention donne plus d'importance aux interactions de l'historique pertinentes pour
  l'article cible.
- Transformer + DCN se situe au niveau de la baseline : il n'apporte pas de gain.

## 7. Conformité au règlement

La page *Baseline* de la compétition précise que, pour la Task 1+2, les données doivent rester les
mêmes et que seules les 128 dimensions d'embedding de `item_info.parquet` peuvent être modifiées.

- L'expérience 1 (0,777601) utilise un embedding `user_id`, traité comme variable *meta* (non
  utilisée) par la baseline : sa conformité n'est pas confirmée. L'AUC de la même architecture
  **sans** `user_id` est indiquée dans le tableau ci-dessus.
- Les informations collaboratives de Task 1 sont calculées à partir des historiques de
  `train.parquet`, sans utiliser les labels de clic. Le règlement mentionne `item_seq.parquet`,
  absent de l'archive x2 : cette substitution est à confirmer.

## 8. Évaluation et résultat officiel

La métrique est l'**AUC** (aire sous la courbe ROC) : plus elle est élevée, mieux le modèle classe
les clics avant les non-clics. Les scores de la section 6 sont des résultats internes sur
validation, pas des scores du leaderboard.

| Soumission Codabench (phase *Never-End Research Phase #2*) | AUC_Task1&2 |
|---|---|
| Modèle soumis : [à compléter] | [à compléter] |

## 9. Ordre d'exécution du pipeline

1. Exécuter `mmctr-x2-final-task1` : télécharge `x2`, construit les embeddings et génère
   `item_info_task1_x2.parquet` (91 718 × 128).
2. Ajouter la sortie de ce notebook en entrée de `mmctr-x2-final-task2`.
3. Exécuter `mmctr-x2-final-task2` : prépare les historiques, entraîne les modèles, compare les
   résultats sur validation et conserve le meilleur checkpoint.
4. Générer `prediction.csv` (colonnes `ID`, `Task1&2`, 343 025 lignes), le zipper et le soumettre
   sur Codabench.

Les notebooks ont été exécutés sur Kaggle (GPU T4). Les chemins exacts des fichiers dépendent de
l'emplacement des datasets et des notebooks dans l'environnement Kaggle.

## 10. Technologies et méthodes

Kaggle Notebooks · Parquet · BERT et CLIP-RN50 (embeddings fournis) · PCA · GRU · Target Attention ·
MLP + Sigmoid · AUC sur validation · baseline FuxiCTR
([reczoo/WWW2025_MMCTR_Challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge)).

## 11. Conclusion et perspectives

Ce projet met en place un pipeline en deux étapes : Task 1 construit des embeddings multimodaux de
128 dimensions pour les articles, Task 2 les réutilise avec les historiques et les informations
contextuelles pour prédire la probabilité de clic. Parmi les expériences rapportées, GRU + Target
Attention obtient la meilleure AUC de validation (0,777601), avec un meilleur checkpoint à
l'époque 4.

**Perspectives**

- Vérifier la conformité de toutes les variables avec le règlement, en particulier `user_id`.
- Améliorer l'architecture et le mécanisme d'attention.
- Poursuivre l'optimisation des hyperparamètres et de la régularisation.
- Documenter l'évaluation finale sur le jeu de test selon le protocole officiel.

## 12. Travail complémentaire

Le dossier [`otto/`](otto/) contient un travail séparé sur la compétition Kaggle OTTO
(recommandation de produits par co-visitation).