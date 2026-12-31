# AI Restaurant — Smart Restaurant Monitoring & Computer Vision

Application web de **vision artificielle** pour surveiller l'occupation d'un restaurant en temps réel à partir d'une vidéo MP4, d'une webcam PC ou d'un flux IP téléphone.

## Utilisation
1. Lance `run.bat` et ouvre `http://127.0.0.1:8000`.
2. Dépose une vidéo ou une photo de la salle sur la page, ou choisis la webcam ou une caméra IP.

C'est tout. L'application cherche les tables toute seule, les dessine sur l'image (vert libre, rouge occupée), compte les clients assis à chaque table et mesure leur temps. La recherche repart de zéro à chaque nouvelle vidéo.

Une vidéo de moins de 3 minutes est d'abord lue une fois en entier, ce qui prend 20 à 60 secondes sans carte graphique. Les tables sont ainsi au bon endroit sur chaque image, même si la caméra bouge ou si le montage change de plan. Une vidéo plus longue ou une caméra en direct est suivie au fur et à mesure, avec quelques secondes de retard après un changement de plan.

## Fonctionnalités actuelles
- **Mode automatique** : tables, places et clients trouvés sans zone à dessiner ni réglage (`app/autotables.py`, `app/seating.py`). La correction à la main reste possible dans l'onglet « Corriger les tables ».
- **Détection & tracking temps réel** avec **YOLO11** (`yolo11n.pt`) et OpenCV (identifiants uniques + compteur de FPS).
- **Anti-faux positifs** : présence minimale configurable (`min_presence_seconds`) avant d'ouvrir une session d'occupation, et délai de grâce (`exit_grace_seconds`) avant libération.
- **Correction manuelle** des tables et du nombre de places dans le navigateur.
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
4. Double-cliquer sur `run.bat` (crée `.venv`, installe ou met à jour les dépendances si besoin et lance le serveur).
5. Ouvrir `http://127.0.0.1:8000`.

Au premier lancement, Ultralytics télécharge `yolo26m-seg.pt` et `yolo26s.pt` (75 Mo environ, connexion Internet requise cette fois-là).

## Structure du projet
```text
AI_Restaurant/
├── app/
│   ├── main.py          # API FastAPI & streaming MJPEG
│   ├── vision.py        # Pipeline YOLO11, tracking, zones, heatmap
│   ├── autotables.py    # Trouve les tables d'une salle inconnue
│   ├── camera.py        # Mesure les mouvements de caméra et les changements de plan
│   ├── rooms.py         # Déplace les tables avec la caméra, plan par plan
│   ├── scout.py         # Première lecture des vidéos courtes
│   ├── seating.py       # Associe chaque client à une table et lisse le compte
│   ├── staff.py         # Sépare les serveurs des clients
│   ├── table_tracker.py # Identité stable des tables (mode table_states)
│   └── database.py      # SQLite, sessions, statistiques & export CSV
├── static/
│   ├── index.html       # Les quatre pages : salle, bilan, correction, réglages
│   ├── style.css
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
├── models/leurres.pt    # Repère lampes, tableaux et comptoirs pris pour des tables (YOLOE-11s)
├── models/personnel.pt  # Modèle serveur / client
├── config.json          # Paramètres IA & polygones des tables
├── requirements.txt
└── run.bat
```

## Mode automatique : résultats par salle
Mesure sur 12 photos de salles d'Open Images, jamais utilisées pour les réglages. Les tables visibles ont été comptées à l'œil par Claude.

| Salle | Tables visibles | Trouvées | En trop |
| --- | --- | --- | --- |
| Salle de réception, vue large | 8 | 7 | 0 |
| Banquet vu de haut | 11 | 8 | 1 |
| Terrasse de nuit | 4 | 4 | 0 |
| Salon de thé en bois | 5 | 3 | 0 |
| Bar, vue basse | 4 | 2 | 0 |
| Diner à banquettes | 6 | 6 | 0 |
| Café, salle verte | 4 | 4 | 1 |
| Café avec banquette | 5 | 4 | 0 |
| Restaurant d'hôtel | 3 | 2 | 0 |
| Salle bondée | 4 | 2 | 1 |
| Restaurant avec miroirs | 2 | 1 | 2 |
| Restaurant décoré | 2 | 2 | 0 |
| **Total** | **58** | **45 (78 %)** | **5** |

Ce qui marche le mieux : une caméra fixe, en hauteur, avec des tables bien visibles. Les tables cachées par des chaises ou des clients sont souvent manquées. Un miroir ou un comptoir peut être pris pour une table. Le nombre de places vient des chaises visibles : c'est une estimation.

Seule une personne restée environ une seconde au même endroit est comptée : les passants ne le sont pas. Une vidéo qui recommence en boucle n'enregistre pas les visites deux fois.

Le résultat reste faible sur les plans filmés à la main en marchant et sur les gros plans d'une seule table, où elle peut être coupée en morceaux.

Une personne qui reste à une seule table est comptée comme cliente, même si sa tenue ressemble à celle d'un serveur : le modèle d'apparence se trompe souvent dans une salle sombre. Un serveur qui reste longtemps à la même table peut donc être compté.

Pour ne pas fausser le nombre de clients, l'application fusionne les deux boîtes d'une même personne, garde un client caché par un serveur debout, et ne compte pas quelqu'un qui marche près d'une table (`app/seating.py`). En gros plan, ou quand la table est presque entièrement cachée, le nombre peut rester inexact.

## Résultats du modèle livré
Ce modèle (`best.pt`) sert au mode « État des tables », choisi dans les réglages avancés.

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
