# AI Restaurant — Smart Restaurant Monitoring & Computer Vision

Application web de **vision artificielle** pour surveiller l'occupation d'un restaurant en temps réel à partir d'une vidéo MP4, d'une webcam PC ou d'un flux IP téléphone.

## Fonctionnalités actuelles
- **Détection & tracking temps réel** avec **YOLO11** (`yolo11n.pt`) et OpenCV (identifiants uniques + compteur de FPS).
- **Anti-faux positifs** : présence minimale configurable (`min_presence_seconds`) avant d'ouvrir une session d'occupation, et délai de grâce (`exit_grace_seconds`) avant libération.
- **Éditeur interactif des zones de tables** directement dans le navigateur (clic souris sur l'image → sauvegarde à chaud dans `config.json`).
- **Heatmap lissée et superposée** sur la vidéo (`GaussianBlur` + opacité configurable).
- **Statistiques & historique SQLite** : courbe d'occupation en direct, résumé par table, export **CSV** et nettoyage de l'historique.
- **Import vidéo** depuis le dashboard (sans renommage manuel).
- **Modèle entraîné sur l'état des tables (`models/best.pt`)** : mode `table_states` (`table_libre`, `table_occupee`, `table_sale` / à nettoyer) activable dans les paramètres IA.
- **Identité stable des tables** : une table masquée un moment garde son numéro et sa visite en cours.

## Installation (Windows)
1. Installer Python 3.10+ (64 bits).
2. Cloner le dépôt :
   ```bash
   git clone https://github.com/AbdellahAjebli/AI-Restaurant.git
   cd AI-Restaurant
   ```
3. Placer une vidéo de test dans `data/` (ex. `data/restaurant.mp4`) **ou** l'importer directement depuis l'interface web.
4. Double-cliquer sur `run.bat` (crée `.venv`, installe les dépendances si besoin et lance le serveur).
5. Ouvrir `http://127.0.0.1:8000`.

Le modèle `yolo11n.pt` est téléchargé automatiquement par Ultralytics au premier lancement (connexion Internet requise la première fois).

## Structure du projet
```text
AI_Restaurant/
├── app/
│   ├── main.py          # API FastAPI & streaming MJPEG
│   ├── vision.py        # Pipeline YOLO11, tracking, zones, heatmap
│   ├── table_tracker.py # Identité stable des tables (mode table_states)
│   └── database.py      # SQLite, sessions, statistiques & export CSV
├── static/
│   ├── index.html       # Tableau de bord + éditeur de zones
│   ├── style.css
│   ├── plan.js          # Plan de salle illustré (tables placées selon la caméra)
│   ├── fonts/           # Polices embarquées (fonctionne hors ligne)
│   └── dashboard.js
├── tests/               # Tests unitaires
├── training/
│   ├── build_dataset.py                  # Télécharge et prépare le dataset livré
│   ├── dataset/annotations.json          # Annotations d'état des tables (images COCO)
│   ├── extract_frames.py                 # Extraction d'images sans doublons
│   ├── split_dataset.py                  # Split train/val/test + stats classes
│   ├── train_local.py                    # Entraînement GPU local
│   ├── evaluate_model.py                 # Évaluation mAP & benchmark FPS
│   ├── data.yaml                         # Config des 3 classes YOLO11
│   ├── AI_Restaurant_Training_Colab.ipynb # Notebook GPU prêt à lancer
│   └── GUIDE_COMPLET_A_Z.md              # Guide complet & plan du rapport
├── data/                # Vidéos de test & base SQLite (ignorés par Git)
├── models/best.pt       # Modèle YOLO11n entraîné sur l'état des tables
├── config.json          # Paramètres IA & polygones des tables
├── requirements.txt
└── run.bat
```

## Résultats du modèle livré
Mesurés sur 64 images de test jamais vues pendant l'entraînement (YOLO11n, `imgsz=640`) :

| Classe | Précision | Rappel | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- |
| Toutes | 0,678 | 0,602 | 0,621 | 0,384 |
| `table_libre` | 0,561 | 0,412 | 0,425 | 0,232 |
| `table_occupee` | 0,707 | 0,576 | 0,612 | 0,407 |
| `table_sale` | 0,766 | 0,818 | 0,826 | 0,512 |

Le modèle repère surtout les tables proches et bien visibles, et manque souvent les petites tables du fond. Il a appris sur des photos COCO, pas sur des vues de caméra de restaurant : pour un usage réel, il faut le réentraîner avec des images du lieu.

## Refaire ou améliorer l'entraînement
```bash
python training/build_dataset.py
python training/train_local.py
python training/evaluate_model.py --model models/best.pt --data datasets/table_states/data.yaml --split test --imgsz 640
```
Ou ouvre `training/AI_Restaurant_Training_Colab.ipynb` dans Google Colab. Les règles d'annotation et l'entraînement sur tes propres vidéos sont dans **[training/GUIDE_COMPLET_A_Z.md](training/GUIDE_COMPLET_A_Z.md)**.

## Tests
```bash
python -m unittest discover tests
```
