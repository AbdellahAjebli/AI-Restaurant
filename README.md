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
- **Les serveurs ne sont pas comptés comme des clients** : un second modèle (`models/personnel.pt`) reconnaît leur tenue, et une personne qui s'arrête à trois tables est aussi classée serveur. Réglable dans les paramètres (`ignore_staff`, `staff_threshold`).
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
│   ├── staff.py         # Sépare les serveurs des clients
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
│   ├── dataset/meva_g421/                # Images de vidéo annotées (MEVA, CC BY 4.0)
│   ├── train_staff.py                    # Entraîne le modèle serveur / client
│   ├── dataset/staff_annotations.json    # Serveurs et clients annotés (COCO, Open Images)
│   ├── extract_frames.py                 # Extraction d'images sans doublons
│   ├── split_dataset.py                  # Split train/val/test + stats classes
│   ├── train_local.py                    # Entraînement GPU local
│   ├── evaluate_model.py                 # Évaluation mAP & benchmark FPS
│   ├── data.yaml                         # Config des 3 classes YOLO11
│   ├── AI_Restaurant_Training_Colab.ipynb # Notebook GPU prêt à lancer
│   └── GUIDE_COMPLET_A_Z.md              # Guide complet & plan du rapport
├── data/                # Vidéos de test & base SQLite (ignorés par Git)
├── models/best.pt       # Modèle YOLO11n entraîné sur l'état des tables
├── models/personnel.pt  # Modèle serveur / client
├── config.json          # Paramètres IA & polygones des tables
├── requirements.txt
└── run.bat
```

## Résultats du modèle livré
YOLO11n, `imgsz=640`, mesuré sur des images jamais vues pendant l'entraînement. « Avant » est le modèle entraîné sur les seules photos COCO, « après » le modèle livré, entraîné aussi sur 126 images de vidéo.

| Test | mAP@50 avant | mAP@50 après | mAP@50-95 avant | mAP@50-95 après |
| --- | --- | --- | --- | --- |
| Photos COCO (64 images) | 0,621 | 0,612 | 0,384 | 0,359 |
| Vidéo, caméra fixe (40 images) | 0,153 | 0,864 | 0,070 | 0,577 |

Détail du modèle livré (mAP@50) :

| Classe | Photos | Vidéo |
| --- | --- | --- |
| `table_libre` | 0,364 | 0,905 |
| `table_occupee` | 0,689 | 0,760 |
| `table_sale` | 0,784 | 0,927 |

La vidéo de test montre d'autres jours, mais la même caméra que l'entraînement : ce score ne prédit pas le résultat dans un autre lieu. Pour un usage réel, il faut réentraîner avec des images du restaurant.

Images de vidéo : [MEVA dataset](https://mevadata.org), Kitware Inc. et IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), extraites, réduites et annotées pour ce projet ([détails](training/dataset/meva_g421/README.md)).

## Serveurs et clients
Modèle YOLO11n de classification, seuil 0,5 choisi sur les photos de validation. Mesure sur 110 photos de test, jamais utilisées pour l'entraînement ni les réglages, une seule image par personne :

| | Avant | Après |
| --- | --- | --- |
| Serveurs comptés comme clients | 124 sur 124 | 28 sur 124 (23 %) |
| Clients pris pour des serveurs | 0 sur 145 | 14 sur 145 (10 %) |

« Avant », l'application ne faisait aucune différence entre les deux. Sur une vidéo, elle juge chaque personne plusieurs fois et tient compte de son parcours, mais ce gain n'a pas été mesuré. Un serveur sans uniforme ni tablier reste difficile à reconnaître, et une personne coupée par le bord de l'image peut être mal classée. Si trop de serveurs sont comptés, baisse le seuil ; si des clients disparaissent, monte-le.

Sources : 447 photos, 1 019 personnes annotées par Claude. [COCO 2017](https://cocodataset.org) (licence de chaque photo dans `training/dataset/staff_annotations.json`, dont beaucoup sans usage commercial) et [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (photos indiquées CC BY 2.0). Les photos ne sont pas copiées dans le dépôt.

## Refaire ou améliorer l'entraînement
```bash
python training/build_dataset.py
python training/train_local.py
python training/evaluate_model.py --model models/best.pt --data datasets/table_states/data_photos.yaml --split test --imgsz 640
python training/evaluate_model.py --model models/best.pt --data datasets/table_states/data_video.yaml --split test --imgsz 640
python training/train_staff.py   # modèle serveur / client
```
Ou ouvre `training/AI_Restaurant_Training_Colab.ipynb` dans Google Colab. Les règles d'annotation et l'entraînement sur tes propres vidéos sont dans **[training/GUIDE_COMPLET_A_Z.md](training/GUIDE_COMPLET_A_Z.md)**.

## Tests
```bash
python -m unittest discover tests
```
