# Guide complet de A à Z — AI Restaurant (Vision Artificielle)

Ce guide regroupe **tout ce qu'il reste à faire** pour transformer ton projet en un **vrai projet de vision artificielle complet**, entraîné, mesuré et prêt pour la soutenance.

---

## Vue d'ensemble des 9 étapes

```text
1. Collecter des vidéos/photos variées
2. Extraire des images uniques      → training/extract_frames.py
3. Annoter les 3 classes            → Roboflow / CVAT
4. Découper train / val / test      → training/split_dataset.py
5. Entraîner YOLO11 sur GPU gratuit → training/AI_Restaurant_Training_Colab.ipynb
6. Intégrer models/best.pt          → Dashboard > Paramètres IA > table_states
7. Évaluer & mesurer les FPS        → training/evaluate_model.py
8. Rédiger le rapport & préparer la démo
9. Pousser la version finale sur GitHub
```

---

## Raccourci — reproduire le modèle livré

Le dépôt contient un premier dataset et le modèle entraîné dessus (`models/best.pt`). Pour tout refaire :

```powershell
.venv\Scripts\python.exe training\build_dataset.py
.venv\Scripts\python.exe training\train_local.py
.venv\Scripts\python.exe training\evaluate_model.py --model models\best.pt --data datasets\table_states\data_photos.yaml --split test --imgsz 640
.venv\Scripts\python.exe training\evaluate_model.py --model models\best.pt --data datasets\table_states\data_video.yaml --split test --imgsz 640
```

Le modèle livré a été obtenu en deux temps : un entraînement sur les photos COCO, puis 20 époques de plus sur photos et vidéo réunies (mêmes réglages, `warmup_epochs=1`, `close_mosaic=5`). `train_local.py` et Colab repartent de `yolo11n.pt` sur l'ensemble, donc leurs chiffres seront un peu différents.

Sur Google Colab, ouvre `training/AI_Restaurant_Training_Colab.ipynb`, choisis un GPU T4 et fais **Exécution > Tout exécuter** : aucun fichier à importer.

### Modèle serveur / client
`models/personnel.pt` évite de compter les serveurs comme des clients. Pour le refaire ou le mesurer :

```powershell
.venv\Scripts\python.exe training\train_staff.py
.venv\Scripts\python.exe training\train_staff.py --evaluate-only
```

Résultats, sources et limites : section « Serveurs et clients » du `README.md`.

### Origine du dataset livré
- **Photos** : COCO 2017 (photos Flickr sous licences Creative Commons, indiquées image par image dans `training/dataset/annotations.json`). Elles ne sont pas copiées dans le dépôt, `build_dataset.py` les télécharge.
- **Vidéo** : 212 images d'une caméra fixe dans le coin café d'une école ([MEVA](https://mevadata.org), Kitware Inc. et IARPA, CC BY 4.0), livrées dans `training/dataset/meva_g421/`. Boîtes et états posés par Claude, jours séparés entre train, val et test.
- **Boîtes des photos** : celles de la classe `dining table` de COCO.
- **État des photos** : proposé par une règle (personne qui touche la table, vaisselle ou nourriture dessus), puis relu visuellement par Claude, qui a écarté les images inadaptées et corrigé les états faux.
- **Limite** : les photos montrent surtout des repas et des salles à manger, et la vidéo vient d'une seule caméra, qui n'est pas dans un restaurant.

---

## Étapes 1 à 5 — Améliorer le modèle avec tes propres vidéos

C'est l'amélioration la plus utile : quelques centaines d'images prises par la caméra réelle.

1. **Collecter** : plusieurs moments de la journée, éclairages et angles, avec l'accord du lieu. Ne publie pas de visages identifiables.
2. **Extraire** les images :
   ```powershell
   .venv\Scripts\python.exe training\extract_frames.py --input data --interval 1.5 --min-diff 2.5
   ```
3. **Annoter** sur Roboflow ou CVAT, avec exactement ces règles :
   - `table_occupee` : au moins une personne assise à la table.
   - `table_sale` : personne à la table, mais nourriture ou vaisselle utilisée dessus.
   - `table_libre` : personne à la table, table vide ou proprement dressée.
   - Encadre la table, y compris quand elle est en partie cachée.
4. **Découper** en train / val / test :
   ```powershell
   .venv\Scripts\python.exe training\split_dataset.py --images datasets\annotated\images --labels datasets\annotated\labels --output datasets\mon_restaurant
   ```
5. **Entraîner** : dans Colab avec la cellule « Utiliser tes propres images », ou en local avec `train_local.py --data datasets\mon_restaurant\data.yaml --model models\best.pt`.

---

## Étape 6 — Intégrer ton modèle entraîné dans l'application

1. Place le fichier téléchargé ici :
   ```text
   AI_Restaurant/models/best.pt
   ```
2. Lance `run.bat` et ouvre `http://127.0.0.1:8000`.
3. Ouvre **Paramètres IA & modèle personnalisé (best.pt)** :
   - **Mode de détection** : `État des tables direct (best.pt : libre/occupée/sale)`
   - **Modèle (.pt)** : `models/best.pt`
   - Clique sur **Appliquer les paramètres**.
4. Lance l'analyse : tu verras directement les tables détectées en **vert (`LIBRE`)**, **rouge (`OCCUPEE`)** et **orange (`A NETTOYER`)** !

Une table garde son numéro tant qu'elle reste au même endroit, même si quelqu'un la cache un moment. Si tu dessines une zone autour d'elle, elle prend le nom de la zone. Le réglage **Mémoire d'une table masquée** fixe combien de temps une table cachée garde son dernier état.

---

## Étape 7 — Évaluation quantitative & benchmark FPS

Pour avoir des chiffres exacts et reproductibles dans ton rapport :

```powershell
# Benchmark vitesse CPU du modèle de base (fonctionne déjà maintenant) :
.venv\Scripts\python.exe training\evaluate_model.py --model yolo11n.pt --video data\restaurant.mp4 --imgsz 480 --max-frames 60

# Évaluation complète + FPS de ton modèle entraîné :
.venv\Scripts\python.exe training\evaluate_model.py --model models\best.pt --data datasets\table_states\data.yaml --split test --video data\restaurant.mp4 --imgsz 480
```

Un rapport JSON horodaté est généré automatiquement dans `training/reports/`.

---

## Étape 8 — Plan complet du rapport & préparation soutenance

### Structure recommandée du rapport (10–15 pages)
1. **Introduction & Problématique** : gestion de salle, attente client, rotation des tables, besoin d'automatisation non intrusive.
2. **État de l'art** : détection d'objets en temps réel (famille YOLO, choix de YOLO11), tracking multi-objets (ByteTrack/BoT-SORT dans Ultralytics).
3. **Architecture du système** : schéma du pipeline (Source vidéo/webcam/IP → YOLO11 → Logique anti-faux positifs / États → Heatmap lissée → SQLite → Dashboard FastAPI).
4. **Jeu de données & Préparation** : sources, nombre total d'images, résolution, tableau de répartition des 3 classes, règles d'annotation, split 70/20/10, augmentations appliquées.
5. **Entraînement & Expérimentations** : hyperparamètres (`imgsz`, `epochs`, `patience`, `batch`), courbes `loss` / `mAP`, comparaison **YOLO11n vs YOLO11s**.
6. **Résultats & Évaluation** :
   - Tableau `mAP@50`, `mAP@50-95`, `Precision`, `Recall` par classe.
   - **Matrice de confusion** + analyse des erreurs (ex. confusion `table_libre` vs `table_sale`).
   - **Benchmark temps réel** : latence (ms) et FPS sur CPU (`imgsz=480` vs `640`) + test qualitatif sur vidéo réelle.
7. **Application finale (Démonstration)** : captures d'écran du dashboard, éditeur de zones, heatmap lissée, courbe d'occupation, export CSV.
8. **Limites & Perspectives** :
   - Occultations fortes, éclairage très faible, généralisation à un autre restaurant.
   - Perspectives : ré-identification client/serveur, détection automatique de file d'attente, alerte temps réel au personnel, déploiement Edge (Jetson / OpenVINO / ONNX).
9. **Conclusion**.

### Questions probables du prof (et comment répondre)
- *« Pourquoi YOLO11n plutôt que Faster R-CNN ? »* → Architecture *single-stage* beaucoup plus rapide sur CPU tout en gardant un bon compromis mAP / vitesse.
- *« Comment évites-tu les faux positifs quand un serveur passe devant une table ? »* → Deux mécanismes : présence minimale (`min_presence_seconds`) avant d'ouvrir une session, + délai de grâce (`exit_grace_seconds`) avant fermeture ; et avec `best.pt`, la classification directe de l'état de la table.
- *« Pourquoi as-tu séparé train/val/test ? »* → Éviter le surapprentissage (*data leakage*) et mesurer la performance réelle sur des images jamais vues.
- *« Quelle est la limite principale de ton dataset ? »* → Taille limitée et diversité de lieux ; on compense en partie par la *data augmentation* (luminosité, flip, mosaic) et on le discute honnêtement dans les limites.

---

## Étape 9 — Mettre à jour GitHub proprement

```powershell
cd C:\Users\HP\OneDrive\Desktop\AI_Restaurant_Project\AI_Restaurant
git status
git add .
git commit -m "Add complete YOLO11 training pipeline, Colab notebook, and evaluation scripts"
git push
```

> Les fichiers lourds (`data/*.mp4`, `data/*.db`, `datasets/`, `runs/`, `*.pt`) sont déjà exclus par `.gitignore` pour garder un dépôt GitHub léger et propre.
