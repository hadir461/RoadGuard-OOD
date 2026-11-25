# Vérifications et sources — premier suivi RoadGuard-OOD

Date de préparation : **10 novembre 2026** (Africa/Lagos). Suivi : **11 novembre 2026**. Ce document décrit les contrôles réellement effectués pour le rapport, et leurs limites. Il ne certifie pas des réalisations absentes.

## 1. Périmètre local inspecté

- Lecture de `AGENTS.md`, `README.md`, `.gitignore`, `requirements-data.txt`, `src/data/audit.py` et `tests/test_audit.py`.
- Inventaire des fichiers suivis et non suivis, examen de `git status`, `git ls-files` et des trois commits existants.
- Examen de `docs/label_map.pbtxt`, de l'arborescence officielle et de la présence des six rapports dans `reports/eda/`. La liste documentaire officielle de fichiers n'est pas utilisée comme preuve de présence locale.
- Lecture et comparaison du JSON, des deux tableaux de comptes, des statistiques dimensionnelles, des anomalies et associations manquantes. Contrôle des sommes et dénominateurs.
- Recompte en lecture seule des images et XML disponibles dans les trois dossiers locaux `train/`, cohérent avec les rapports : India 7 706/7 706, Japan 10 506/10 506, Czech 2 829/2 829.
- Aucun entraînement, inférence YOLO, téléchargement de dataset, modification du code existant ou des rapports d'audit existants. Pas de commit, push ou suppression.

La recherche de documents a été limitée aux noms demandés dans les dossiers pertinents : `Documents/ING5`, `Downloads`, `Desktop` et pièces jointes Codex. Aucun autre contenu personnel n'a été analysé.

| Document demandé | Résultat |
|---|---|
| `RoadGuard_OOD_Cadrage_DeepLearning_MLOps_Nour_Ben_Hassine_Hadir_Felli.pdf` | D'abord retrouvé dans `Downloads`, 12 pages, daté du 30/10/2026. Une version locale `recommendation/RoadGuard_OOD_Cadrage_DeepLearning_MLOps_Nour_Ben_Hassine_Hadir_Felli-3.pdf` a été ajoutée pendant la préparation et consultée avant livraison : ses 12 pages reprennent le contenu, mais les anciennes dates sont retirées. Cette version non datée est la référence du rapport final. Les anciens statuts ne remplacent pas l'inspection actuelle. |
| `Guide_Projet_Deep_Learning_Avance.pdf` | Retrouvé dans `Downloads`, puis dans `recommendation/`. Texte extrait identique, 11 pages ; consulté notamment pour l'axe 3, livrables, calendrier, barème et modalités techniques sans slides. |
| `recommendations-prof-deep-learning.txt` | Nom exact non retrouvé, mais une note équivalente `recommendation/recommendation.txt.txt` a été ajoutée pendant la préparation et lue intégralement au contrôle final. Elle est signée Haythem, sans date explicite. |

La note de l'enseignant **valide le sujet et son orientation générale**. Elle recommande l'audit avant les partitions, la prévention des fuites ID/OOD, une baseline YOLO11n solide avant les variantes et l'équilibre entre analyse Deep Learning et infrastructure. Ces points sont intégrés en introduction et dans la priorité donnée à B0. La note ne valide pas explicitement un découpage chiffré ni le choix définitif du pays cible ; aucune date de correspondance n'est inventée.

Le guide décrit la soutenance finale, avec un calendrier de module plus long. Le présent livrable répond à la demande particulière d'un **premier suivi de 15 minutes**, sans prétendre que cette organisation est une nouvelle instruction de l'enseignant. La date finale et le budget restant sont à confirmer.

## 2. Tests effectivement exécutés

Le fichier de tests définit **27 méthodes de test** : les 16 tests initiaux et 11 tests supplémentaires. La suite a été exécutée avec succès dans l'environnement virtuel déjà présent : Python 3.13.13, Pillow 13.0.0, cohérent avec `requirements-data.txt`. La sortie complète de la dernière vérification figure dans `preuves/tests_unittest.txt`.

Une première tentative dans le bac à sable a produit des `PermissionError / WinError 5` sur les dossiers temporaires, avant l'exécution utile des tests. La relance autorisée hors du bac à sable a réussi. Ce blocage d'environnement ne doit être présenté ni comme un défaut corrigé du code ni comme une validation réussie de la première tentative. Le Python global a Pillow 12.3.0 ; le résultat retenu dans le rapport est celui de `.venv`, avec Pillow 13.0.0.

Couverture observée : XML valides/mal formés/illisibles, encodage non supporté, classes, géométries et limites, dossier vide/absent, associations isolées par pays et partition, doublons de noms, statistiques, CSV, décodage synthétique, absence de Pillow et préservation d'exemples sources. Aucune mesure de couverture de code n'a été calculée. Aucun test ne prouve l'exhaustivité sémantique des annotations réelles.

## 3. Résultats locaux intégrés et interprétation

| Indicateur | Valeur vérifiée dans les rapports existants |
|---|---:|
| Images / XML / associations uniques | 21 041 / 21 041 / 21 041 |
| Objets XML, toutes étiquettes | 34 702 |
| Instances D00/D10/D20/D40 | 25 046 |
| Boîtes cibles valides selon le contrôle géométrique | 25 045 |
| Étiquettes hors cible | 9 656 |
| XML sans objet | 6 472 |
| XML invalides ou illisibles signalés | 0 |
| Échecs de décodage consignés | 0 sur 21 041 tentatives |
| Écarts de dimensions XML/image | 0 |
| Associations manquantes ou ambiguës | 0 |
| Boîtes géométriquement invalides | 1 |

- Les 25 046 instances cibles incluent la boîte D20 de largeur nulle de `Japan_001265.xml`, objet 4 : `(198,474,198,475)`. Les statistiques géométriques l'excluent.
- Les autres étiquettes sont D44 = 5 057, D50 = 3 581, D43 = 793, D01 = 179, D11 = 45, D0w0 = 1. Elles sont **hors taxonomie cible** ; aucune équivalence ni correction n'est inférée. Décider d'une politique avant conversion.
- Les XML sans objet sont India 3 921/7 706 (50,88 %), Japan 794/10 506 (7,56 %), Czech 1 757/2 829 (62,11 %). Ce ne sont pas automatiquement des négatifs fiables. Un XML sans objet est différent d'un XML ayant seulement des objets hors cible.
- Il existe 36 boîtes dont un minimum vaut zéro et 5 480 touchant une dimension maximale. Ces constats motivent le contrôle empirique RDD2022, sans prouver la convention exacte d'inclusivité des pixels. Le mode historique VOC est conservé.
- Le graphique représente les **instances cibles par pays**, normalisées par 6 831, 16 470 et 1 745 objets respectivement. Il ne représente pas le nombre d'images contenant chaque classe, et n'inclut pas les classes supplémentaires.
- Les statistiques globales de boîtes du JSON comprennent les étiquettes hors cible ; les statistiques par classe cible les séparent. Les dimensions d'images proviennent des XML.

L'audit complet n'a pas été relancé pour rédiger le document : ses rapports ont été lus et leurs comptes de fichiers vérifiés localement. Le JSON actuel ne porte pas de date d'exécution ou version du moteur ; une date de modification du fichier ne prouve pas sa date d'exécution. Les empreintes des fichiers sources sont conservées dans `preuves/etat_local.json` pour identifier le jeu de rapports utilisé, pas pour certifier l'intégrité des images.

## 4. Recherche documentaire et références

Les métadonnées et contenus ci-dessous ont été consultés pour préparer la synthèse. La bibliographie finale comprend douze entrées, dont le retour pédagogique local. Cela n'affirme pas que Nour et Hadir avaient personnellement lu intégralement tous ces textes avant la préparation du rapport.

| Référence | Source primaire consultée | Vérification / limite |
|---|---|---|
| Arya, Maeda, Ghosh, Toshniwal et Sekimoto (2024), **RDD2022**, *Geoscience Data Journal* 11(4), 846–862 | [Wiley, DOI 10.1002/gdj3.260](https://rmets.onlinelibrary.wiley.com/doi/10.1002/gdj3.260) | HTML intégral accessible ; métadonnées, objectifs, description, évolution et limites exploités. Année de l'article : 2024 ; année du dépôt : 2022. |
| Li, Yin, Lei, Zhang et Yan (2024), **RDD-YOLO**, *Applied Sciences* 14(8), 3360 | [MDPI](https://www.mdpi.com/2076-3417/14/8/3360), [PDF original](https://mdpi-res.com/d_attachment/applsci/applsci-14-03360/article_deploy/applsci-14-03360.pdf) | HTML et PDF de 17 pages accessibles ; méthodes et protocole examinés : base YOLOv8x, SimAM, GhostConv, interpolation bilinéaire, validation 30 % du train officiel. Les scores des auteurs ne sont pas intégrés comme résultats du projet. |
| Arya, Maeda, Ghosh, Toshniwal et Sekimoto (2021), **RDD2020**, *Data in Brief* 36, 107133 | [DOI](https://doi.org/10.1016/j.dib.2021.107133), [PDF de l'article disponible via PMC](https://rcastoragev2.blob.core.windows.net/e81011e4a3ec9200a47f03a883a1a215/PMC8166755.pdf) | PDF de 7 pages accessible et contenu exploité. La page HTML PMC a rencontré un contrôle de navigateur ; cela n'empêchait pas la consultation du PDF. |
| Dépôt RDD2022, version 1 (2022) | [Notice Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547/1), DOI `10.6084/m9.figshare.21431547.v1` | Notice, auteurs, volume, pays et mention CC BY 4.0 consultés. Le résolveur DOI a renvoyé 403 dans un accès ; la notice a été ouverte directement. Aucune archive téléchargée. |
| Ressource officielle Sekilab | [RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector) | README consulté ; mention CC BY-SA 4.0 pour les images, distincte de MIT pour le code. Clarification par archive nécessaire. |
| Gulrajani et Lopez-Paz, **In Search of Lost Domain Generalization** | [arXiv:2007.01434](https://arxiv.org/abs/2007.01434) | Métadonnées et résumé consultés uniquement. L'entrée bibliographique cite la prépublication 2020 ; aucune lecture du contenu intégral ni reproduction de DomainBed n'est revendiquée. OpenReview était protégé par un contrôle de navigateur. |
| Redmon, Divvala, Girshick et Farhadi, **You Only Look Once** | [arXiv:1506.02640, version 5 de 2016](https://arxiv.org/abs/1506.02640) | Métadonnées et résumé consultés pour le principe de détection en un passage. Pas utilisé pour décrire l'architecture interne de YOLO11. |
| Ultralytics YOLO11 | [Documentation officielle](https://docs.ultralytics.com/models/yolo11/) | Variante nano, poids pré-entraînés et export consultés. Les 2,6 M paramètres et 6,5 GFLOPs sont des données documentaires, pas des mesures locales à quatre classes. Aucun article scientifique YOLO11 n'est inventé. |
| Métriques de détection | [Documentation officielle Ultralytics](https://docs.ultralytics.com/guides/yolo-performance-metrics/) | Définitions consultées. La page actuelle mentionne aussi d'autres versions de YOLO ; les définitions générales ne signifient pas que notre projet change de modèle. |

Les trois articles demandés sont donc accessibles dans une version de contenu exploitable. **Contenu complet non consulté pour les compléments** : DomainBed et article original YOLO ; seules leurs notices/résumés ont été utilisés. Les tableaux et schémas du rapport sont originaux ; aucune figure d'article ou photographie du dataset n'a été réutilisée.

## 5. Git et statuts

Jalons vérifiés : `1e0214f` (06/11, initialisation), `491cccc` (06/11, audit initial), `b31c100` (07/11, audit enrichi). L'état initial était `main...origin/main` sans modification suivie, avec `docs/` et `reports/` non suivis. Les gros fichiers de données et poids sont exclus par la configuration existante ; la présence de règles d'exclusion n'est pas une preuve que DVC est configuré.

Le code local ne contient pas de scripts de splits/conversion/entraînement, run MLflow, configuration DVC, export de modèle, backend, frontend, Docker Compose ou workflow CI. Ces composants sont **prévus**, pas partiellement opérationnels. L'audit ne contrôle que l'ambiguïté des noms, pas les doublons exacts ou quasi-doublons d'images.

## 6. Compilation, rendu et portabilité

- Aucun `pdflatex`, XeLaTeX, LuaLaTeX, latexmk ou BibTeX autonome n'était trouvé dans le PATH et les emplacements usuels vérifiés.
- Tectonic **0.17.0** portable a été téléchargé depuis sa publication GitHub officielle dans `tmp/pdfs/tooling/`, avec contrôle du SHA-256 publié lorsque fourni par l'API. Son cache de ressources LaTeX est celui de Tectonic ; aucune distribution TeX système ni dépendance Python du projet n'a été installée ou modifiée.
- Compilation finale réelle : Tectonic (moteur dérivé de XeTeX), BibTeX 0.99d, `unsrtnat`. **11 pages : couverture + 9 pages principales + 1 page de bibliographie**. Pas d'avertissement LaTeX restant de débordement, citation/référence indéfinie ou glyphe manquant. Les premières erreurs de style TikZ et de ressources de police ont été corrigées dans les nouveaux fichiers ou résolues par le cache.
- Contrôle visuel effectué sur les **11 pages rendues en PNG à 144 dpi**, ainsi que sur le graphique. Alignements, tableaux, marges, liens et lisibilité vérifiés ; le libellé 100 % du graphique a été replacé dans son cadre.
- Le rendu utilise pypdfium2 **5.15.2**, installé avec `--target` dans `tmp/pdfs/rendering/`, sans modification de `.venv`. Ce moteur et le compilateur ne font pas partie du dossier à importer.
- `main.tex` utilise `article`, T1/UTF-8, Babel français, Latin Modern, packages usuels et BibTeX. Aucun `minted`, shell-escape, fontspec, police propriétaire, image distante ou chemin Windows absolu dans les sources LaTeX. Les PDF de figures sont intégrés avec des chemins relatifs.
- Une compilation **pdfLaTeX native n'a pas été exécutée** : l'exécutable n'était pas installé. Le source est préparé pour ce moteur standard ; la compilation et l'import effectifs dans Prism restent à vérifier dans votre compte.

La documentation OpenAI consultée sur les [fichiers LaTeX et leur aperçu](https://learn.chatgpt.com/docs/artifacts-viewer) ne permet pas d'établir le libellé exact de l'import ZIP dans Prism. Les instructions fournies indiquent la structure à importer et une solution par ajout de fichiers, sans prétendre avoir testé l'interface Prism.

## 7. À confirmer par Nour et Hadir

1. Date finale, budget restant et priorité pédagogique de l'ablation B1 ou B2.
2. Choix définitif de Czech comme domaine OOD, avant entraînement ; pas d'optimisation sur ses scores.
3. Traitement des objets hors cible et XML sans objet ; inspection de la boîte de largeur nulle, sans correction automatique du brut.
4. Conditions de licence des archives exactes et des futurs logiciels/poids diffusés.
5. Import et recompilation dans Prism, partage entre vous deux, puis répétition chronométrée du plan oral.

Seuls de nouveaux livrables dans ce dossier et des outils/intermédiaires dans `tmp/pdfs/` ont été créés. Le répertoire temporaire contient des binaires et rendus locaux : **ne pas l'ajouter à Git**. Les fichiers existants, données, modèles et configurations ont été conservés. Aucune étape de la feuille de route n'a été commencée automatiquement.
