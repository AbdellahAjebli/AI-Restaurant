# Images de vidéo MEVA (caméra G421)

- **Source** : [MEVA dataset](https://mevadata.org) (Multiview Extended Video with Activities), Kitware Inc. et IARPA.
- **Licence** : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([texte publié par MEVA](https://mevadata.org/resources/MEVA-data-license.txt)).
- **Modifications** : 212 images extraites de 143 vidéos, réduites à 960 pixels de large. Les boîtes et l'état des tables ont été ajoutés pour ce projet, par Claude, sans relecture humaine.
- **Vidéo d'origine** : champ `video` de chaque image dans `annotations.json`, à lire après l'adresse `bucket`.

| Split | Jours (mars 2018) | Images | libre | occupée | sale |
| --- | --- | --- | --- | --- | --- |
| train | 5, 7, 11, 12 | 126 | 286 | 197 | 159 |
| val | 13 | 46 | 64 | 43 | 29 |
| test | 9, 15 | 40 | 34 | 100 | 61 |

Les jours sont séparés, mais la caméra est la même partout : c'est le coin café d'une école, pas un restaurant. Les tables « sales » sont surtout des tables où restent des gobelets.
