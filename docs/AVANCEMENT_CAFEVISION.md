# État d’avancement CaféVision

Mis à jour le 10 décembre 2026.

## Ce qui est en place

- **Modèle** : YOLO11n entraîné sur trois classes (`cup`, `bottle`, `glass`), mAP50 0,97 sur le jeu de test (détails dans `model.md`). Les poids restent hors du dépôt.
- **Vision Core (API + interface web)** : `cafevision/api.py` sert l’interface `cafevision/web/` :
  - tableau de bord (activité, latence, confiance, répartition par classe) ;
  - analyse photo en mémoire, sans enregistrement d’image ;
  - live tracking avec suivi IoU, préchauffage du modèle et bandeau d’état ;
  - accès protégé par jeton (`CAFEVISION_API_TOKEN`) pour un déploiement distant.
- **Module Caisse** (`cafevision/pos/`) :
  - connecteurs par clé API (SumUp, Square, Zettle, Loyverse, Lightspeed X, Clover, Shopify, Odoo, Hiboutik) ;
  - webhook universel et import CSV pour toute autre caisse ;
  - synchronisation automatique, correspondance produits → contenants, rapprochement ventes / passages filmés.
- **App mobile** (`mobile/`, Expo Go) : mêmes quatre modules que le web, même design.
- **Console de développement** (`dashboard.py`) : calibration, annotation, évaluation, benchmark, Dataset Studio.

## Vérifications

- Suite Python complète : `python -m pytest` (voir `verifier.cmd`).
- App mobile : `npx tsc --noEmit` et `npx expo lint` sans erreur.
- Interface web et app testées dans un navigateur headless avec une caméra simulée : détection, suivi, journal et envoi des observations au rapprochement.

## Reste à faire

- Tester l’app sur un téléphone réel avec Expo Go et le modèle réel.
- Valider le rapprochement sur une vraie journée de service (caisse connectée + caméra au comptoir).
- Reprendre le déploiement sur le serveur (mis en pause).
