# Plan d'integration du modele CaféVision

## Objectif et limites

Ce document planifie l'integration du modele de detection entraine dans l'application CaféVision, ainsi que la publication du code et de sa configuration sur GitHub.

GitHub doit contenir le code source, les tests, la documentation et les parametres non sensibles. Le dataset, les videos privees, les secrets et les poids binaires du modele restent hors du depot. Le checkpoint `best.pt` est conserve sur Google Drive et localement.

## Etat connu du modele

Evaluation rapportee sur le jeu `test` :

| Mesure | Resultat |
| --- | ---: |
| Images / instances | 657 / 893 |
| Precision (P) | 0.944 |
| Rappel (R) | 0.927 |
| mAP50 | 0.9695 |
| mAP50-95 | 0.8847 |

Resultats mAP50-95 par classe : `cup` 0.880, `bottle` 0.891, `glass` 0.883.

Les parametres indiques dans le guide d'entrainement sont 50 epoques, `imgsz=640`, `batch=8`, GPU Colab et `patience=10`. Ces parametres doivent etre confirmes depuis les resultats de la session d'entrainement avant d'etre inscrits comme metadonnees definitives.

### Architecture et classes verifiees

Le checkpoint local a ete inspecte : son architecture declaree est `yolo11n.yaml` et ses noms de classes sont `{0: cup, 1: bottle, 2: glass}`. Le rapport d'evaluation affiche egalement `YOLO11n summary`. Le guide `docs/entrainement_google_colab.md` indique actuellement `YOLO("yolo26n.pt")`; il faudra clarifier cette difference dans le guide apres avoir confirme que le checkpoint inspecte est bien celui issu de cette session d'entrainement.

La correspondance de classes est confirmee; la verification des sommes SHA-256, des parametres exacts du run et de la provenance/licence reste a faire.

## Plan de travail

### 1. Verifier et inventorier les artefacts

- [x] Inspecter l'architecture et les noms/ordre des classes : `yolo11n.yaml`, `cup`, `bottle`, `glass`.
- [ ] Confirmer que `best.pt` local est identique au checkpoint sauvegarde sur Drive (taille et SHA-256).
- [ ] Verifier les parametres exacts du run, la licence et la provenance du checkpoint.
- Garder une copie de secours sur Drive.
- Creer un petit manifeste versionnable (par exemple `models/beverage_v1/model-metadata.json`) avec le nom du modele, sa somme SHA-256, ses classes, ses parametres verifies, ses metriques, sa date et la provenance/licence connue. Ne pas y inclure de chemin personnel, de jeton ou de cle.
- Ne pas ajouter les poids ou le dataset a Git. Si un partage du checkpoint est necessaire, utiliser Drive ou un stockage d'artefacts prive avec acces controle.

### 2. Integrer les poids dans l'application

- Examiner le parcours d'inference existant avant de le modifier : `cafevision/video.py`, `cafevision/detection.py`, `dashboard.py` et `cafevision/__main__.py`.
- [x] Configurer le chemin local avec `CAFEVISION_MODEL_PATH`, ou `--model` dans la CLI. Le defaut historique reste `yolo11n.pt`; aucun fallback silencieux n'est ajoute.
- Garder les poids dans un emplacement local ignore par Git. Documenter comment les obtenir depuis Drive et comment renseigner le chemin.
- [x] Etendre le filtre `cafevision/detection.py` pour conserver `glass` avec `cup` et `bottle`; le test unitaire correspondant passe.
- Ne pas confondre la categorie visuelle du contenant avec le type de boisson : le modele ne detecte pas, a lui seul, si une tasse contient du cafe ou du the.

### 3. Valider le comportement

- [x] Ajouter les tests unitaires pour `glass` et la configuration de chemin par variable d'environnement.
- [x] Executer les tests video/detection cibles : 56 tests passent.
- [ ] Executer la suite complete et tester avec le checkpoint local reel.
- Faire une evaluation sur le split de test du dataset, puis une verification visuelle sur des images nouvelles et des videos representatives.
- Verifier les faux positifs, les objets manques, les confidences et le comportement de comptage/tracking; conserver les metriques et les observations dans la documentation, sans publier d'images privees.
- Tester le lancement du dashboard avec le chemin du modele configure, puis tester explicitement le cas ou le modele est absent.

### 4. Documenter et publier le code sur GitHub

- [x] Mettre a jour le README avec la configuration du chemin de modele personnalise et les commandes d'utilisation.
- Garder `model.md`, le code, les tests et les metadonnees non sensibles dans Git.
- Avant tout commit, examiner `git status`, `git diff` et `git diff --cached`; ne pas embarquer des modifications preexistantes sans les avoir revues.
- Verifier explicitement les exclusions Git et le contenu du commit avant le push. Ne jamais utiliser `git add .` sans avoir inspecte tous les fichiers proposes.
- Ne pousser aucun dataset, checkpoint `.pt`, video privee, environnement virtuel, cache ou fichier `.env`.

## Competences / skills suggerees pour les phases suivantes

Ces skills sont des aides de travail, pas des dependances a installer ni des autorisations de publier des fichiers :

1. `python-fact-grounded-coding` — verifier les symboles, types et comportements Python existants avant de changer l'inference.
2. `implementing-code` — realiser ensuite une integration ciblee avec des tests relies aux exigences.
3. `runtime-validation` — organiser la validation de lancement et des parcours de bout en bout.
4. `webapp-testing` — tester le dashboard Streamlit dans un navigateur apres l'integration.

Pour la presente etape de planification/documentation, aucune de ces skills n'est necessaire pour installer ou entrainer le modele.

## Git ignore et fichiers a publier

Le `.gitignore` actuel exclut deja notamment :

- `.venv/`, caches Python et caches pytest;
- `data/`, `dataset_studio_nouveau/`, `outputs/`, videos, exports et rapports locaux;
- `models/` et les poids `*.pt`, `*.pth`, `*.onnx`, `*.ckpt`, `*.safetensors`;
- `.env`, `.env.*`, `*.pem` et `*.key`.

Ces regles sont appropriees pour garder le dataset et les poids hors de Git. Comme `.env.*` ignore aussi un eventuel modele `.env.example`, si un exemple sans valeur secrete est ajoute ulterieurement, ajouter apres ces regles dans `.gitignore` :

```gitignore
!.env.example
```

Le fichier `.env.example` ne doit contenir que des noms de variables et des valeurs vides/fictives; il ne doit jamais contenir de vrai secret.

## Secrets et API

Aucune cle ou aucun secret n'est necessaire pour charger localement `best.pt` et executer l'inference.

- Roboflow : `ROBOFLOW_API_KEY` n'est necessaire que si un script telecharge des donnees privees depuis Roboflow. La garder dans l'environnement local ou dans le gestionnaire de secrets du service; ne jamais la mettre dans Git, le notebook partage, `model.md` ou le manifeste.
- GitHub : un push depuis un poste configure avec Git Credential Manager n'exige pas de jeton dans le projet. Si une automatisation GitHub Actions en a vraiment besoin, creer un secret dans les parametres du depot et ne donner que les permissions minimales.
- Ne pas creer de `GITHUB_TOKEN`, de cle Roboflow ou de cle API fictive dans le code. Ne pas demander, afficher ou enregistrer une valeur de secret dans ce document.
- Si un secret est accidentellement publie, le revoquer/faire tourner immediatement, puis retirer le secret de l'historique Git; effacer le fichier dans un commit ulterieur ne suffit pas.

## Criteres de fin

- Le checkpoint et le dataset restent sauvegardes hors du depot.
- L'architecture, les classes et la provenance du checkpoint sont verifiees et documentees.
- Le dashboard peut charger explicitement le checkpoint personnalise; l'absence de poids produit une erreur claire.
- `cup`, `bottle` et `glass` passent correctement par la detection et les tests.
- Les tests et la validation visuelle sont termines.
- Le commit contient uniquement du code, des tests et de la documentation non sensible; aucun secret, dataset ou poids n'est pousse.
