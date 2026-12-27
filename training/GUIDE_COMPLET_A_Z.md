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

## Étape 1 — Collecter des photos & vidéos réelles

Pour un modèle fiable (qui ne fait pas du surapprentissage sur une seule vidéo) :
- **Objectif minimum** : **300 à 600 images** annotées (idéal : **800–1200 images**).
- **Diversité obligatoire** :
  - Plusieurs angles (plan large, hauteur, oblique).
  - Plusieurs éclairages (midi/soleil, soir/artificiel).
  - Les **3 états bien représentés** :
    - `table_libre` (propre, personne assise, prête à accueillir)
    - `table_occupee` (clients assis à table)
    - `table_sale` (personne assise, mais assiettes/verres/déchets encore présents)
- **Sources** :
  - Tes propres vidéos courtes filmées avec un téléphone (avec accord du lieu, ou mise en scène simple dans une cafétéria/salle de cours/maison !).
  - Datasets publics complémentaires sur **Roboflow Universe** (mots-clés : `restaurant table occupancy`, `empty dirty table`, `dining table detection`).
- **Bon sens / éthique** : évite de diffuser des visages identifiables sur GitHub (les vidéos dans `data/` sont déjà ignorées par `.gitignore`).

---

## Étape 2 — Extraire les images depuis tes vidéos

Place tes vidéos dans `AI_Restaurant/data/`, puis lance :

```powershell
cd C:\Users\HP\OneDrive\Desktop\AI_Restaurant_Project\AI_Restaurant
.venv\Scripts\python.exe training\extract_frames.py --input data --interval 1.5 --min-diff 2.5
```

- `--interval 1.5` : prend 1 image toutes les 1,5 secondes.
- `--min-diff 2.5` : ignore automatiquement les images presque identiques.
- Résultat : toutes les images `.jpg` vont dans `datasets/raw_images/`.

---

## Étape 3 — Annoter les 3 classes (`table_libre`, `table_occupee`, `table_sale`)

Outil recommandé : **Roboflow** (gratuit, simple, dans le navigateur) ou **CVAT**.

1. Crée un projet **Object Detection** sur https://roboflow.com
2. Importe les images de `datasets/raw_images/`.
3. Crée **exactement** ces 3 noms de classes (respecte l'orthographe) :
   - `table_libre`
   - `table_occupee`
   - `table_sale`
4. **Règles d'annotation cohérentes** (très important pour le score mAP !) :
   - Encadre **la table entière + ses chaises immédiates** si des clients y sont assis.
   - Si un client est assis (même seul) → `table_occupee`.
   - Si un serveur passe juste à côté sans client assis et table propre → `table_libre`.
   - Si aucun client n'est assis mais il reste assiettes/verres/serviettes → `table_sale`.
   - Si la table est partiellement cachée à plus de 30 %, annote quand même la partie visible (le modèle apprendra à gérer l'occultation).
5. **Si tu utilises Roboflow** : exporte au format **YOLOv11** (avec option *70% train / 20% valid / 10% test*).
   - Tu peux ensuite uploader le `.zip` directement dans le notebook Colab !
6. **Si tu annotes en local (LabelImg / CVAT)** : passe à l'étape 4.

---

## Étape 4 — Découper en `train / val / test` (si annotation locale)

```powershell
.venv\Scripts\python.exe training\split_dataset.py --images datasets\annotated\images --labels datasets\annotated\labels
```

Le script vérifie :
- Chaque fichier `.txt` YOLO (coordonnées dans `[0, 1]`, classes valides `0, 1, 2`).
- La **distribution des classes** (note ces chiffres pour ton rapport !).
- Génère `datasets/table_states/` et son `data.yaml`.

Puis compresse le dossier `datasets/table_states/` en `table_states.zip`.

---

## Étape 5 — Entraîner YOLO11 sur Google Colab (GPU gratuit)

Ton PC n'a pas de GPU CUDA, donc Google Colab est beaucoup plus rapide (10–25 min au lieu de plusieurs heures).

1. Ouvre https://colab.research.google.com
2. Clique sur **Importer un notebook** → choisis `training/AI_Restaurant_Training_Colab.ipynb`.
3. Active le GPU : **Exécution → Modifier le type d'exécution → GPU T4**.
4. Exécute les cellules dans l'ordre :
   - Cellule 1 : installation Ultralytics + vérification GPU.
   - Cellule 2 : upload `table_states.zip` (ou option API Roboflow).
   - Cellule 4 : entraînement **YOLO11n** (`epochs=80`, `patience=20`).
   - Cellule 5 : affiche les courbes (`results.png`, matrice de confusion, PR curve, prédictions).
   - Cellule 6 : affiche les scores officiels sur **`test`** (`mAP@50`, `mAP@50-95`, `Precision`, `Recall`).
   - Cellule 7 (bonus !) : compare **YOLO11n vs YOLO11s**.
   - Cellule 8 : télécharge **`best.pt`** et **`rapport_metriques_yolo11.zip`**.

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
