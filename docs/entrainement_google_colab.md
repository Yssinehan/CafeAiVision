# Entraîner CaféVision dans Google Colab

Le dépôt contient le code, pas les images, les annotations ni les poids du modèle. Ne les ajoute pas à GitHub. Colab utilise un environnement temporaire : garde une copie du dataset et des résultats sur Google Drive.

## Préparer Colab

1. Ouvre un nouveau notebook Colab et sélectionne **Exécution > Modifier le type d'exécution > GPU**.
2. Clone le dépôt et installe le paquet d'entraînement :

```python
!git clone https://github.com/Yssinehan/CafeAiVision.git /content/CafeAiVision
!pip install -q ultralytics
```

3. Place le dossier `roboflow_beverage_v1_3classes` sur Google Drive sous `MyDrive/CafeVision/`. Il doit contenir `data.yaml` et les dossiers `train`, `valid` et `test`.
4. Monte Drive et copie les données sur le disque temporaire de Colab :

```python
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
import shutil

source = Path("/content/drive/MyDrive/CafeVision/roboflow_beverage_v1_3classes")
dataset = Path("/content/datasets/roboflow_beverage_v1_3classes")
shutil.copytree(source, dataset, dirs_exist_ok=True)
```

## Lancer un entraînement

Cette cellule adapte `data.yaml` au chemin Colab, vérifie le GPU et démarre un entraînement de départ. Ajuste `epochs` et `batch` selon le GPU effectivement attribué.

```python
import yaml
import torch
from ultralytics import YOLO

assert torch.cuda.is_available(), "Aucun GPU Colab actif : sélectionne un runtime GPU."

data_yaml = dataset / "data.yaml"
config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
config["path"] = str(dataset)
data_yaml.write_text(
    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)

model = YOLO("yolo26n.pt")
model.train(
    data=str(data_yaml),
    epochs=50,
    imgsz=640,
    batch=8,
    device=0,
    project="/content/cafevision_runs",
    name="beverage_v1",
    patience=10,
)
```

Ne considère pas les poids comme prêts avant d'avoir examiné les métriques et testé les détections sur des images ou vidéos représentatives. Un entraînement plus long n'est pas forcément meilleur si les annotations, les classes ou les données de validation posent problème.

## Sauvegarder les résultats sur Drive

```python
run_dir = Path(model.trainer.save_dir)
destination = Path("/content/drive/MyDrive/CafeVision/training_runs/beverage_v1")
shutil.copytree(run_dir, destination, dirs_exist_ok=True)
print("Poids :", destination / "weights" / "best.pt")
```

Ne publie pas de clé Roboflow, jeton GitHub, identifiant privé ou donnée personnelle dans le notebook ou dans le dépôt.
