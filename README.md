# CaféVision AI

Cette version regroupe un dashboard, le package `cafevision/` et le Dataset Studio (`cafevision_dataset_studio/`).

## Structure

```text
CafeVision_AI/
├── dashboard.py
├── dataset_studio_app.py
├── cafevision/                  # détection, suivi et comptage
├── cafevision_dataset_studio/   # annotation et export du dataset
├── scripts/                     # import et outils de dataset
├── tests/
├── docs/                        # dont le guide Google Colab
├── requirements*.txt
└── README.md
```

## Installation et lancement

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

Pour installer les dépendances de test et exécuter les tests :

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Données, vidéos et modèles

Le dépôt contient le code, mais pas les poids IA, les vidéos privées ni le dataset. Les dossiers locaux de données et les fichiers de modèles sont exclus par `.gitignore`. Ne publie pas d'images ou d'annotations sans vérifier leur licence et les droits associés.

Les classes Dataset Studio concernent les **contenants**, non les boissons exactes. Les annotations événements Ground Truth restent distinctes des bounding boxes.

Le Dataset Studio et son CLI utilisent par défaut `dataset_studio_nouveau/`, un dossier local indépendant des liens vers l'ancien projet. Son contenu est ignoré par Git. Le Studio accepte les vidéos et les images fixes JPEG, PNG ou WebP.

L'objectif est un détecteur à trois classes : `cup` (tasse/mug), `bottle` (bouteille) et `glass` (verre). Les scènes de table sont pertinentes si les récipients sont visibles ; les objets hors de ces trois classes ne sont pas annotés. Lors de l'ajout de données, privilégier des images représentatives et des annotations cohérentes.

Pour réutiliser un export Roboflow déjà annoté, télécharger l'export YOLO puis le normaliser sans refaire les boîtes :

```powershell
& ".\.venv\Scripts\python.exe" "scripts\import_roboflow_yolo.py" `
  "C:\chemin\vers\roboflow-export.zip" `
  "dataset_studio_nouveau\roboflow_beverage_v1_3classes" `
  --rights-confirmed --rights-note "Licence Roboflow vérifiée"
```

Le convertisseur conserve les splits train/validation/test, regroupe les sous-classes en `cup`, `bottle` et `glass`, retire les annotations `tin can` tout en gardant les images, et écrit un `import_report.json`. Les noms trop longs pour Windows sont raccourcis de façon déterministe et leur correspondance est inscrite dans le rapport. Il refuse une destination existante et ne modifie pas l'archive source. Les images sans annotation ne sont acceptées qu'avec `--allow-unlabeled`.

Les poids ne sont pas inclus dans le dépôt. L'inférence nécessite un modèle obtenu séparément.

## Entraînement dans Google Colab

Voir [docs/entrainement_google_colab.md](docs/entrainement_google_colab.md) pour entraîner avec un GPU Colab. Le code peut être cloné depuis GitHub, mais le dataset doit être fourni séparément ; les dossiers de données, médias et poids locaux sont exclus par `.gitignore`.
