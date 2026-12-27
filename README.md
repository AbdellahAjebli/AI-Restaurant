# AI Restaurant — Smart Restaurant Monitoring & Computer Vision

Application web de **vision artificielle** pour surveiller l'occupation d'un restaurant en temps réel à partir d'une vidéo MP4, d'une webcam PC ou d'un flux IP téléphone.

## Fonctionnalités actuelles
- **Détection & tracking temps réel** avec **YOLO11** (`yolo11n.pt`) et OpenCV (identifiants uniques + compteur de FPS).
- **Anti-faux positifs** : présence minimale configurable (`min_presence_seconds`) avant d'ouvrir une session d'occupation, et délai de grâce (`exit_grace_seconds`) avant libération.
- **Éditeur interactif des zones de tables** directement dans le navigateur (clic souris sur l'image → sauvegarde à chaud dans `config.json`).
- **Heatmap lissée et superposée** sur la vidéo (`GaussianBlur` + opacité configurable).
- **Statistiques & historique SQLite** : courbe d'occupation en direct, résumé par table, export **CSV** et nettoyage de l'historique.
- **Import vidéo** depuis le dashboard (sans renommage manuel).
- **Prêt pour un modèle personnalisé (`best.pt`)** : mode `table_states` (`table_libre`, `table_occupee`, `table_sale` / à nettoyer) activable dans les paramètres IA.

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
│   └── database.py      # SQLite, sessions, statistiques & export CSV
├── static/
│   ├── index.html       # Dashboard web + éditeur de zones
│   ├── style.css
│   └── dashboard.js
├── training/
│   ├── extract_frames.py                 # Extraction d'images sans doublons
│   ├── split_dataset.py                  # Split train/val/test + stats classes
│   ├── train_local.py                    # Entraînement GPU local
│   ├── evaluate_model.py                 # Évaluation mAP & benchmark FPS
│   ├── data.yaml                         # Config des 3 classes YOLO11
│   ├── AI_Restaurant_Training_Colab.ipynb # Notebook GPU prêt à lancer
│   └── GUIDE_COMPLET_A_Z.md              # Guide complet & plan du rapport
├── data/                # Vidéos de test & base SQLite (ignorés par Git)
├── models/              # Futur modèle entraîné best.pt (ignoré par Git)
├── config.json          # Paramètres IA & polygones des tables
├── requirements.txt
└── run.bat
```

## Entraînement personnalisé (de A à Z)
Suis le guide détaillé dans **[training/GUIDE_COMPLET_A_Z.md](training/GUIDE_COMPLET_A_Z.md)** :
1. Extraire des images depuis tes vidéos (`training/extract_frames.py`).
2. Annoter les 3 classes (`table_libre`, `table_occupee`, `table_sale`) sur Roboflow ou CVAT.
3. Entraîner YOLO11 sur Google Colab avec `training/AI_Restaurant_Training_Colab.ipynb`.
4. Placer `best.pt` dans `models/` et activer le mode `table_states` dans **Paramètres IA**.
5. Lancer `training/evaluate_model.py` pour obtenir les chiffres du rapport (`mAP@50`, `Precision`, `Recall`, FPS).
