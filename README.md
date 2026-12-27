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
   git clone https://github.com/TON-UTILISATEUR/AI_Restaurant.git
   cd AI_Restaurant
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
├── data/                # Vidéos de test & base SQLite (ignorés par Git)
├── models/              # Futur modèle entraîné best.pt (ignoré par Git)
├── config.json          # Paramètres IA & polygones des tables
├── requirements.txt
└── run.bat
```

## Prochaines étapes (entraînement personnalisé)
- Extraire des images depuis des vidéos de restaurant réelles.
- Annoter les 3 classes : `table_libre`, `table_occupee`, `table_sale`.
- Entraîner YOLO11 (sur Google Colab GPU) pour produire `models/best.pt`.
- Activer le mode `table_states` dans **Paramètres IA** et évaluer (`mAP@50`, `Precision`, `Recall`, matrice de confusion).
