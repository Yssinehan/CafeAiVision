# CaféVision AI

Détection des contenants au comptoir (tasses, bouteilles, verres) avec un modèle YOLO,
suivi en direct et rapprochement avec les ventes de la caisse. Le projet comprend :

- **Vision Core** : API FastAPI et interface web (tableau de bord, analyse photo, live tracking, caisse) ;
- **l'app mobile** Expo (`mobile/`) avec les mêmes quatre modules ;
- **le module Caisse** (`cafevision/pos/`) : connexion par clé API, webhook ou import CSV ;
- **la console de développement** Streamlit et le **Dataset Studio** pour annoter et évaluer.

## Structure

```text
CafeVision_AI/
├── cafevision/                  # vision : détection, suivi, comptage
│   ├── api.py                   # API FastAPI (sert aussi l'interface web)
│   ├── web/                     # interface web Vision Core
│   └── pos/                     # module Caisse (connecteurs, rapprochement)
├── mobile/                      # app Expo (Supervision, Photo, Live, Caisse)
├── cafevision_dataset_studio/   # annotation et export du dataset
├── dashboard.py                 # console de développement (Streamlit)
├── dataset_studio_app.py        # page Dataset Studio de la console
├── scripts/                     # import Roboflow
├── tests/
├── docs/                        # avancement, guide Google Colab
├── model.md                     # plan et métriques du modèle
├── lancer_cafevision.cmd        # lance l'API + l'interface web
├── lancer_console_dev.cmd       # lance la console de développement
├── verifier.cmd                 # tests Python + vérification de l'app mobile
└── requirements*.txt
```

## Installation et lancement

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\lancer_cafevision.cmd
```

L'interface web s'ouvre sur `http://localhost:8000/`. Le modèle est lu dans
`models\beverage_v1\best.pt` (ou `CAFEVISION_MODEL_PATH`).

Pour installer les dépendances de test et tout vérifier (tests Python, TypeScript et lint de l'app) :

```powershell
python -m pip install -r requirements-dev.txt
.\verifier.cmd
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

Pour utiliser le checkpoint CaféVision personnalisé, place-le localement dans
`models/beverage_v1/best.pt` (ce dossier et les fichiers `.pt` sont ignorés par Git),
puis définis son chemin avant de lancer le dashboard. Le checkpoint vérifié est un
YOLO11n avec les classes `cup`, `bottle` et `glass` :

```powershell
$env:CAFEVISION_MODEL_PATH = "models\beverage_v1\best.pt"
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Le parcours d'analyse vidéo et la commande CLI utilisent cette variable si `--model`
n'est pas précisé. Pour la CLI, `--model "models\beverage_v1\best.pt"` permet aussi
de choisir explicitement un checkpoint. Sans variable ni option, le modèle conserve
son comportement précédent et utilise `yolo11n.pt`. Les modèles personnalisés restent
locaux; ne pas pousser les poids ou le dataset sur GitHub.

## Interface web CaféVision (Vision Core)

L'interface web destinée aux utilisateurs est servie par l'API FastAPI elle-même
(`cafevision/web/`, sans framework ni étape de build). Elle contient trois modules :

- **Tableau de bord** — analyses, contenants détectés, latence d'inférence, confiance,
  activité des 60 dernières minutes, répartition et confiance par classe, journal des
  dernières photos. Les analyses de l'app mobile y apparaissent aussi.
- **Analyse photo** — glisser-déposer ou parcourir (JPEG, PNG, HEIC, WebP, AVIF, TIFF…,
  15 Mo max), cadres de détection superposés et liste des contenants.
- **Live tracking** — webcam du navigateur, suivi des objets avec identifiants,
  confirmation sur 2 images, compteurs de contenants uniques et journal d'entrées/sorties.

Lancement sur le PC : double-clic sur `lancer_cafevision.cmd`, puis
`http://localhost:8000/`. Le navigateur n'autorise la webcam qu'en HTTPS ou sur
`localhost`. Seules des métadonnées sont journalisées (heure, classes, confiances,
latence) dans `CAFEVISION_DATA_DIR/activity.sqlite3`, conservées 30 jours ; aucune
image n'est stockée.

Les outils de développement (calibration, annotation, évaluation, benchmark,
Dataset Studio) restent dans la console Streamlit `dashboard.py`, lancée par
`lancer_console_dev.cmd`. Elle n'est pas déployée sur le serveur.

En production, `cafevision.secure_api:app` exige `Authorization: Bearer
<CAFEVISION_API_TOKEN>` sur toutes les routes `/api/` ; l'interface demande alors la
clé d'accès au premier chargement.

### Module Caisse (04)

Le module **Caisse** relie la caisse enregistreuse du café pour suivre les ventes et les
comparer aux contenants vus par le live tracking. Les connecteurs sont en **lecture
seule** (`cafevision/pos/`) : rien n'est jamais écrit dans la caisse.

| Mode | Caisses | Ce que le commerçant fournit |
|---|---|---|
| Clé API | SumUp, Square, Zettle, Loyverse, Lightspeed Retail (X-Series), Clover, Shopify, Odoo, Hiboutik | la clé ou le jeton généré dans son back-office (+ domaine / identifiant selon la caisse) |
| Webhook universel | toute caisse capable d'appeler une URL, directement ou via Zapier / Make | rien : CaféVision génère une URL secrète `/hooks/pos/<jeton>` |
| Import CSV | toute caisse qui exporte ses ventes | le fichier d'export (colonnes détectées automatiquement, séparateur `;` ou `,`, décimales à virgule) |

Lightspeed Restaurant (K-Series), Tiller, L'Addition et Zelty n'offrent pas de clé
générable par le commerçant (accès partenaire / OAuth) ou pas de documentation publique :
utilisez le webhook ou l'import CSV.

- **Sécurité** : la clé est testée puis stockée uniquement côté serveur dans
  `CAFEVISION_DATA_DIR/pos_secrets.json` (droits 0600) ; l'API ne renvoie qu'un indice
  masqué (`••••1234`). Le jeton du webhook n'est stocké que haché (SHA-256). Les adresses
  saisies (Odoo, Shopify, Hiboutik, Lightspeed) sont validées, en HTTPS seulement, sans
  redirection ni adresse privée.
- **Synchronisation** : 7 jours d'historique à la connexion, puis toutes les 2 min si
  `CAFEVISION_POS_SYNC=1` (activé par `lancer_cafevision.cmd`), en relisant les 30
  dernières minutes. Hiboutik est synchronisé toutes les heures (quota de 10 000 appels
  par mois).
- **Rapprochement** : chaque contenant confirmé par le live tracking est enregistré
  (`/api/observations`, sans image). Une vente n'est comparée que si la caméra filmait
  à ce moment-là (± la fenêtre choisie) ; le tableau « Produits → contenant attendu »
  indique dans quoi chaque produit est servi (suggestion automatique modifiable). Les
  écarts sont des pistes à vérifier, jamais des preuves de non-encaissement.

### Tester l'application native avec Expo Go

L'application Expo Go est dans `mobile/`. Elle utilise le modèle YOLO local via l'API
Python du PC ; le checkpoint n'est ni copié dans l'application ni envoyé à Expo.
L'interface web est disponible sur `http://localhost:8000/` une fois l'API lancée.

1. Dans un terminal PowerShell à la racine du dépôt, lance l'API (le serveur doit rester
   ouvert pendant le test mobile) :

   ```powershell
   $env:CAFEVISION_MODEL_PATH = "models\beverage_v1\best.pt"
   .\.venv\Scripts\python.exe -m uvicorn cafevision.api:app `
     --host 0.0.0.0 --port 8000
   ```

2. Dans un deuxième terminal, démarre le serveur Expo :

   ```powershell
   Set-Location mobile
   npx expo start --lan
   ```

3. Installe **Expo Go** sur le téléphone, connecte le PC et le téléphone au même Wi-Fi
   privé, puis scanne le QR code affiché dans le terminal.
4. L’app utilise automatiquement l’adresse du serveur Expo pour joindre l’API sur le
   port 8000. Si l’API utilise une autre adresse, définis `EXPO_PUBLIC_CAFEVISION_API_URL`
   avant de démarrer Expo.
5. L’app reprend les quatre modules de l’interface web, dans la barre d’onglets :
   - **01 Supervision** : indicateurs, flux d’analyse sur 60 minutes, répartition par classe.
   - **02 Photo** : **Photographier**, **Galerie** ou **Fichiers**, puis **Analyser l’image**.
   - **03 Live** : **Démarrer le suivi**, puis autorise la caméra. Chaque contenant
     confirmé est compté une fois et transmis, sans image, au rapprochement de caisse.
   - **04 Caisse** : connexion d’une caisse (clé API, webhook ou CSV), ventes,
     rapprochement avec la caméra, correspondance produits → contenants.

L’app mobile accepte JPEG, PNG/APNG, WebP, HEIC/HEIF, AVIF, GIF, TIFF, BMP/DIB,
JPEG 2000, ICO/ICNS, TGA, PCX, PBM/PGM/PPM et QOI. L’API vérifie le contenu du
fichier et limite chaque image à 15 Mo et 30 mégapixels. Elle analyse une seule
image par fichier, par exemple la première image d’un GIF animé ou la première page d’un TIFF.

L'API est accessible sur le réseau local sans authentification afin qu'Expo Go puisse
l'utiliser. Autorise le port 8000 uniquement sur le pare-feu du réseau privé de confiance ;
ne redirige pas ce port vers Internet et n'envoie pas de photos sensibles.

Pour ouvrir la caméra depuis un téléphone, le navigateur exige une origine HTTPS de
confiance. Sur le PC Windows qui exécute CaféVision et un réseau Wi-Fi privé :

1. Installe [mkcert](https://github.com/FiloSottile/mkcert) et relève l'adresse IPv4
   locale du PC avec `ipconfig`.
2. Crée un certificat local pour cette adresse (remplace `192.168.1.50` par l'adresse
   réelle du PC) :

   ```powershell
   New-Item -ItemType Directory -Force .local-certs | Out-Null
   mkcert -install
   mkcert -cert-file .local-certs\cafevision.pem `
     -key-file .local-certs\cafevision-key.pem `
     192.168.1.50 localhost 127.0.0.1
   ```

3. Pour que le téléphone fasse confiance au certificat, installe sur le téléphone le
   certificat d'autorité `rootCA.pem` indiqué par `mkcert -CAROOT`. Ne copie jamais
   `rootCA-key.pem`; c'est la clé privée de l'autorité.
4. Lance le dashboard depuis la racine du dépôt :

   ```powershell
   $env:CAFEVISION_MODEL_PATH = "models\beverage_v1\best.pt"
   .\.venv\Scripts\python.exe -m streamlit run dashboard.py `
     --server.address 0.0.0.0 `
     --server.port 8502 `
     --browser.gatherUsageStats false `
     --server.sslCertFile ".local-certs\cafevision.pem" `
     --server.sslKeyFile ".local-certs\cafevision-key.pem"
   ```

5. Connecte le téléphone au même Wi-Fi, puis ouvre
   `https://192.168.1.50:8502` en remplaçant l'adresse par celle du PC. Autorise l'accès
   à la caméra dans le navigateur.

Le serveur Streamlit n'a pas d'authentification applicative. Utilise uniquement un
réseau privé de confiance, limite l'autorisation du pare-feu Windows au réseau privé,
et ne redirige pas le port vers Internet. Les certificats locaux, clés TLS et secrets
Streamlit sont exclus de Git par `.gitignore`.

## Entraînement dans Google Colab

Voir [docs/entrainement_google_colab.md](docs/entrainement_google_colab.md) pour entraîner avec un GPU Colab. Le code peut être cloné depuis GitHub, mais le dataset doit être fourni séparément ; les dossiers de données, médias et poids locaux sont exclus par `.gitignore`.
