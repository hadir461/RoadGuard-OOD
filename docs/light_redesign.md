# RoadGuard-OOD — console Light Premium

## Portée

Refonte incrémentale de React/Vite JavaScript, à partir de la console existante.
Ni les traitements de fichiers/EXIF, ni le client HTTP, ni le contrat FastAPI
ne sont réécrits. Modèle B2 ONNX, checkpoints, datasets, splits, backend et MLflow
restent inchangés. Aucune nouvelle dépendance, migration TypeScript ou publication.
Les modifications locales précédentes et les anciens rapports sont préservés.

L'empreinte avant intervention est dans
`reports/application/light_redesign/before_sha256.json`. Le bilan final compare
les sources protégées et les fichiers de dépendances à cet état, pas seulement
à Git, car le frontend était déjà non suivi dans le dépôt.

## Thème et identité

Fond `#F7F9F7`, surfaces blanches, vert nuit `#123D43`, émeraude `#128772`, ambre
`#E49B59`. Les boutons principaux emploient un émeraude plus foncé `#0F7664`
pour le contraste du texte blanc. Le panneau modèle est maintenant clair lui
aussi ; le fond sombre du visualiseur reste réservé à l'image.

Typographie système Segoe UI Variable/Segoe UI et accent Georgia existant,
sans font distante. Grilles fluides, bordures fines, rayons modérés et retours
à la ligne pour noms de fichiers, versions et empreintes. Les couleurs de
D00/D10/D20/D40 viennent toujours de `api.js`, y compris dans la taxonomie.

`light.css` est la couche produit importée après `styles.css` et `console.css`.
Elle conserve les fondations d'analyse déjà testées et regroupe thème clair,
sidebar, nouvelles vues et leurs media queries. Aucun changement de coordonnées
n'est associé au CSS.

Logo **vectoriel original**, route et cadre de vision :

```text
frontend/public/brand/
  logo-light.svg       nom complet, fond clair
  logo-dark.svg        nom complet, fond foncé
  symbol-light.svg     symbole compact, fond clair
  symbol-dark.svg      symbole compact, fond foncé
  favicon.svg          symbole simplifié, cadre adaptatif pour l'onglet
```

Les SVG sont transparents, sans image externe ni JavaScript. Le symbole ne
contient pas de texte, pour son usage à petite taille. Le wordmark utilise des
polices système. Source géométrique : `frontend/scripts/create-brand.mjs`.
Le générateur initial refuse l'écrasement ; les assets sont déjà livrés et
aucune génération n'est requise pour lancer l'application. Variantes visibles
et téléchargeables dans À propos. La lisibilité pixel réelle à 16/24 px reste
à contrôler visuellement dans le navigateur indisponible durant cette tâche.

## Navigation et état

Routage léger par hash dans `navigation.js`, sans React Router ni nouvelle route
FastAPI. L'ouverture sans hash conserve la vue d'analyse initiale, compatible
avec les habitudes et tests précédents. Les liens profonds fonctionnent sur
un hébergement statique sans règle de réécriture serveur :

| Hash | Contenu réel |
|---|---|
| `#/overview` | État API, moteur, image courante, dimensions et résultat courant de session |
| `#/analysis` | Import, aperçu orienté, prédiction, boîtes, détails et secours PNG existants |
| `#/model` | Métadonnées API, seuil réel, artefact/SHA, classes et limites de lecture |
| `#/experiments` | Instantané historique B0–B3 vérifié, pas un suivi en direct |
| `#/about` | Objectif universitaire, limites scientifiques et fichiers du logo |

L'état reste dans `App` : changer de vue ne recrée pas le client, ne relance
pas une inférence, ne perd pas le fichier et ne révoque pas son aperçu. Les
composants d'aperçu peuvent se remonter avec leur ResizeObserver, en gardant
les coordonnées JSON. Une requête déjà lancée peut se terminer pendant qu'une
autre vue est ouverte ; son résultat reste disponible au retour.

Sidebar desktop étendue par défaut, rétractable à 76 px, avec labels accessibles
et état actif `aria-current="page"`. Sur mobile/tablette <=980 px, le bouton de
menu ouvre un dialogue modal avec arrière-plan inerte, verrouillage du scroll,
focus initial, piège Tab/Shift+Tab, fermeture Escape/bouton/fond et retour au
déclencheur. La navigation ferme le panneau et place le focus dans le contenu.
Le passage au desktop libère le document et retire le mode modal.

Les cibles **375, 768, 1280 et 1440 px** sont couvertes par des tests de requêtes
media **simulées**, pour le comportement JavaScript de navigation. Elles ne
constituent pas un test de débordement ou de rendu CSS dans un vrai navigateur.

## Données d'expériences et provenance

`src/data/experiments.json` est un **instantané historique embarqué**. Il ne fait
aucun appel au serveur MLflow, n'annonce aucun run en cours et ne change aucun
alias du Model Registry. La date affichée est la date de génération du snapshot,
pas une date d'entraînement. Les sessions utilisateur ne sont pas présentées
comme de la télémétrie de production.

`scripts/export-experiments.mjs` a relu les quatre `results.csv`, contrôlé leur
SHA contre `reports/mlflow_step4/inventory_final.json`, puis comparé le maximum
de validation au résultat archivé. Les configurations, résumés de datasets et
manifestes associés sont également contrôlés. Aucun poids ou dataset n'est copié
dans les assets frontend.

| Expérience | Images train | Meilleure époque CSV | mAP50-95 validation ID |
|---|---:|---:|---:|
| B0 | 5 000 | 50 | 0,17778 |
| B1 | 5 000 | 50 | 0,18303 |
| B2 | 12 673 | 49 | 0,21214 |
| B3 | 14 427 | 48 | 0,21518 |

Validation India/Japan commune, 1 583 images. Maximum CSV, distinct d'une
réévaluation de best.pt. Gain B3 +0,00304 sous le seuil préalable +0,010 :
décision historique B2 champion, sans promotion automatique. Aucun score de
test/Czech n'est affiché comme critère de sélection. La vue indique explicitement
que Czech déjà consulté reste diagnostique post hoc.

Le script d'export refuse d'écraser le snapshot existant. Il a servi à sa
création vérifiée ; un futur rafraîchissement doit faire l'objet d'une mise à
jour explicite et contrôlée, pas d'un faux suivi automatique au lancement.

## Bibliothèques et mouvement

Aucun package ajouté, `package.json` et `package-lock.json` inchangés.

- [Tailwind CSS v4/Vite](https://tailwindcss.com/docs/installation/using-vite) :
  étudié ; ses utilitaires et son plugin ne sont pas nécessaires pour cette
  évolution des styles existants.
- [Motion for React](https://motion.dev/docs/react-accessibility) : étudié ;
  transitions de grille/sidebar de 180 ms, apparition de vues en opacité de
  160 ms et résultats de 180 ms sont réalisables en CSS. Pas de boucle.
- [Lucide React](https://lucide.dev/guide/react) : étudié ; le système SVG
  existant reste cohérent et ne nécessite pas une seconde bibliothèque.

`prefers-reduced-motion` désactive aussi la transition de la grille racine.
Aucune animation ne déplace une boîte dans son viewBox. Lors de la rétraction,
image et rectangles partagent toujours le même espace SVG ; les étiquettes
s'adaptent via l'observateur existant.

## Préservation du parcours d'analyse

JPEG/PNG, drop, limites réellement reçues, FormData original et aperçu EXIF
sont conservés. Pas de mock de prédiction par défaut, retry automatique ou
nouveau seuil configurable depuis l'interface. Une action explicite d'analyse
fait un seul `POST /predict`. Les détails, bascules et changements de vue ne
déclenchent pas de POST. Le PNG serveur reste un recours explicite en cas de
désaccord d'orientation, avec seconde inférence annoncée.

Les états hors ligne, chargement, erreur, modèle simulé refusé et zéro détection
restent couverts par les tests antérieurs. Une absence de détection ne signifie
pas une absence de dégradation. L'API reste indépendante de l'interface et de
MLflow au démarrage.

## Validation et limites

Les résultats finaux et empreintes sont dans
`reports/application/light_redesign/validation.json`. Les tests incluent les
**33 tests React précédents, inchangés**, et **10 nouveaux cas** : cinq vues
utiles, état actif, pas de requêtes supplémentaires, conservation du résultat,
rétraction clavier, quatre largeurs simulées, focus mobile/Escape/scroll,
navigation/resize et liens profonds. Les 45 tests Python API/ONNX/CORS existants
ont aussi été exécutés. Le build Vite est vérifié séparément.

Un premier test de boucle de focus a révélé un ordre de résultats de sélecteur
DOM différent dans l'environnement de test. La liste des contrôles est désormais
explicitement normalisée dans l'ordre du document. Le test d'activation et de
retour de focus passe sans désactiver le comportement demandé.

Revue navigateur tentée via l'inventaire de computer-use : **le browser access
host est indisponible**. L'accès natif Chrome avait été refusé lors de la tâche
précédente ; ce refus n'a pas été contourné. **Aucune capture réelle desktop ou
mobile n'a été produite et aucun rendu aux quatre largeurs n'est certifié.**
Les coordonnées SVG sont testées, mais EXIF natif, débordements, focus visuel et
lisibilité du logo à petite taille restent à examiner dans Chrome/Edge. Aucun
score WCAG global n'est revendiqué.

## Commandes PowerShell

Depuis la racine, seulement si le backend n'est pas déjà démarré :

```powershell
$env:MODEL_VERSION = 'B2'
$env:MODEL_PATH = 'artifacts/roadguard_B2_onnx/B2_best.onnx'
& .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Dans un autre terminal, seulement si Vite n'est pas déjà actif :

```powershell
Set-Location frontend
# Poste neuf seulement : npm.cmd ci
$env:VITE_API_BASE_URL = 'http://127.0.0.1:8000'
npm.cmd run dev
```

Ouvrir `http://127.0.0.1:5173/#/overview` ou `#/analysis`. Ports stricts,
origines CORS inchangées. Les serveurs déjà actifs ont été réutilisés.

```powershell
# Depuis frontend/
npm.cmd test
npm.cmd run build
# Un nouveau nom pour ne pas écraser les preuves HTTP :
npm.cmd run test:integration -- --report ../reports/application/light_redesign/http_recheck_01.json --check-fallback

# Depuis la racine
& .\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_onnx_engine tests.test_cors -v
```

Revue humaine restante : ouvrir les cinq vues à chaque largeur, rétracter le
menu avec une image chargée, tester le dialogue au clavier, contrôler les SVG
et les EXIF miroir/tournés, les noms longs et la provenance dépliée, puis tester
mouvement réduit et état API hors ligne. Arrêt après le redesign frontend ;
aucune expérience B4 ni étape DVC/Docker/CI engagée.
