# MM-CTR Challenge - Task 1 + 2

Projet de Web Analytics : participation au Multimodal CTR Prediction
Challenge (WWW 2025 EReL@MIR Workshop), sur le dataset MicroLens-1M.
Les deux tâches sont réalisées en cascade et soumises sur Codabench
(phase "Never-End Research Phase #2").

## Approche (Task 1 + Task 2 en cascade)
- **Task 1 - embeddings d'items** (`task1_embeddings/notebook1_embeddings.ipynb`) :
  embeddings d'images CLIP (ViT-B/32, 512 dim) concaténés avec un vecteur de tags
  (SVD, 32 dim), puis PCA en 128 dimensions (83 % de variance conservée). Le fichier
  produit a le même format que celui de la baseline.
- **Task 2 - modèle CTR** (`task2_ctr_model/notebook2_ctr.ipynb`) : DIN (baseline
  FuxiCTR), historique de 64 items, entraîné avec les embeddings d'origine puis avec
  les nôtres. 5 époques maximum, on garde le meilleur modèle selon l'AUC de validation.

Les deux tâches sont entraînées séparément : le modèle CTR lit simplement un fichier
d'embeddings produit à part. Aucune donnée externe, aucun ensemble, aucune feature
supplémentaire.

## Notebooks Kaggle
- Task 1 : mmctr-task1-embeddings
- Task 2 : mmctr-task2-ctr

## Résultats (AUC de validation, 10 000 échantillons)
| Expérience | AUC | Logloss |
|---|---|---|
| Baseline (embeddings d'origine) | 0,8119 | 2,4189 |
| Nos embeddings (Task 1) | 0,7905 | 2,2716 |

Score Codabench (AUC_Task1&2, test complet) : à compléter après la soumission.

## Lecture des résultats
- Nos embeddings obtiennent une AUC plus basse que la baseline (-0,021), mais un
  logloss plus bas : le classement des items est moins bon, les probabilités un peu
  mieux calibrées.
- Le dataset ne fournit pas de titres exploitables dans `item_info` : nos embeddings
  viennent surtout des images. L'écart peut venir de cette absence de texte ou de la
  réduction PCA (83 % de variance) ; ces hypothèses ne sont pas testées.
- Le logloss de validation reste élevé alors que la perte d'entraînement chute :
  signe de sur-apprentissage, non corrigé ici.
- Limites : 5 époques, une seule combinaison d'hyperparamètres, validation de 10 000
  lignes (des écarts de l'ordre de 0,005 d'AUC peuvent n'être que du bruit).

## Reproduire
Notebooks exécutés sur Kaggle (GPU T4), avec le dataset `www2025_mmctr_data`. Deux
ajustements par rapport à la baseline officielle : renommage de `hist_seq` en
`item_seq` (noms de colonnes du dataset Kaggle) et configuration réduite à une seule
combinaison d'hyperparamètres.

## Fichiers
- `task1_embeddings/` : extraction des embeddings
- `task2_ctr_model/` : entraînement et prédiction du modèle CTR
- `results/mmctr/` : résultats finaux de validation (`baseline.csv`, `mine.csv`)
- `otto/` : travail complémentaire sur la compétition Kaggle OTTO

## Références
- Baseline : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- Challenge : https://erel-mir.github.io/challenge/mmctr-track2/
- Codabench : https://www.codabench.org/competitions/5372/