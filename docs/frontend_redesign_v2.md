# RoadGuard-OOD — Frontend Redesign V2

## Périmètre et état vérifié

Cette refonte continue le frontend existant. Aucun changement de FastAPI,
des contrats, de l'inférence, des checkpoints, des données ou de MLflow.
Les modifications locales préexistantes sont préservées ; aucun commit/push.
La comparaison d'empreintes est faite avec l'état de début de tâche, car le
frontend était déjà non suivi dans Git. Elle est archivée dans
`reports/application/redesign_v2/`.

## Organisation et direction visuelle

Six vues locales : `#/overview`, `#/analysis`, `#/experiments`, `#/model`,
`#/help`, `#/about`. L'ouverture sans hash conserve l'analyse, pour préserver
le parcours existant. La sidebar regroupe inspection, compréhension et projet.
Elle passe de 240 à 76 px sur desktop ; à 980 px et moins, c'est un dialogue
avec focus piégé, Escape, fond inerte et restitution du focus.

Fond `#F7F9F7`, panneaux blancs, vert nuit `#123D43`, émeraude `#128772`,
cuivre discret. Typographie système Segoe UI Variable/Segoe UI, sans requête
de police distante. Rayons partagés de 16 px, grilles régulières, ombres fines,
textes secondaires contrastés et focus explicite. Le logo SVG original et ses
cinq variantes sont inchangés ; sa présentation est affinée dans la sidebar
et dans la page À propos.

Le dashboard combine quatre KPI, un graphique expérimental, une répartition
des détections, la session illustrée et la décision de champion archivée.
L'analyse rapproche le visualiseur et le résultat, nomme son état courant et
fait apparaître le panneau de résultats. La page modèle sépare provenance et
taxonomie ; la FAQ répond aux questions d'import, scores, absence de détection,
PNG de secours et limites. À propos présente le parcours image/API/ONNX/inspection.

## Composants et dépendances

`App.jsx` garde l'état et les opérations d'analyse. `ConsoleViews.jsx` est un
petit aiguillage vers `src/pages/`. `components/ui.jsx` fournit les en-têtes,
KPI, badges, états vides, cadres de graphique et sections animées.
`charts.jsx` porte les deux visualisations ; `SourceDetails.jsx` expose les preuves.
Les règles produit restent regroupées dans `light.css`, après les fondations
CSS existantes. Aucune migration CSS ni reconstruction du frontend.

Une seule dépendance directe ajoutée : **motion 14.14.0**, version fixée dans
package.json et le lockfile, compatible avec React 19. Les icônes SVG locales
et les graphiques natifs suffisent : pas de Tailwind, Lucide ou Recharts ajouté.
Motion gère apparition des pages/KPI/résultats et entrée/sortie interrompable du
menu mobile. Les durées vont de 180 à 280 ms, avec échelonnement court des sections.
Le bureau utilise la transition CSS de grille. Les préférences de mouvement réduit
suppriment durées/délais et transitions CSS. Aucune boucle décorative.

**Les coordonnées SVG des détections ne sont jamais animées.** Le conteneur image
apparaît par opacité ; les boîtes gardent le viewBox de l'image orientée. Les
animations de fermeture n'exposent pas un dialogue déjà fermé aux technologies
d'assistance et n'en prolongent pas le verrouillage clavier.

Références : [Motion AnimatePresence](https://motion.dev/docs/react-animate-presence),
[Motion et accessibilité](https://motion.dev/docs/react-accessibility).

## Sources des graphiques et KPI

Les barres utilisent exclusivement l'instantané préexistant
`frontend/src/data/experiments.json`, conservé octet pour octet. Les SHA-256
des quatre results.csv qu'il cite ont de nouveau été vérifiés. Les valeurs
sont des **maxima journalisés de mAP50–95 de validation ID** :

| Expérience | mAP50–95 ID | mAP50 à la même époque | Époque |
|---|---:|---:|---:|
| B0 | 0,17778 | 0,41308 | 50 |
| B1 | 0,18303 | 0,41789 | 50 |
| B2 | 0,21214 | 0,48208 | 49 |
| B3 | 0,21518 | 0,47146 | 48 |

Le graphique affiche ces mAP50–95 en pourcentage, sur un axe commun partant
de zéro. La page Expériences affiche aussi l'échelle 0–1 et les paramètres
archivés. Ce n'est ni une réévaluation de best.pt ni du tracking live MLflow.
Gain B3–B2 : +0,00304, sous le critère historique +0,010 ; B2 reste champion.
Czech n'intervient pas dans cette sélection. Les métriques par classe des
quatre runs n'étant pas dans cet instantané, aucun radar n'est inventé.

Le donut compte les boîtes D00/D10/D20/D40 du **seul résultat courant**. Avant
analyse, les données sont indisponibles, et non égales à zéro. Une analyse
réussie sans détection a son propre état, avec sa limite d'interprétation.
Ce graphique ne mesure ni gravité ni distribution du dataset. Les KPI prennent
version/seuil dans metadata et effectif/temps dans la réponse `/predict`.
Le temps moteur API inclut pré/post-traitement et exclut l'upload ; ce n'est
pas une latence utilisateur de bout en bout. Aucune persistance d'historique
de session n'est ajoutée.

## Validation réellement exécutée

- **51 tests React réussis** : les 43 précédents préservés et 8 nouveaux tests.
  Nouveaux contrôles : données absentes versus zéro détection, classes/secteurs,
  valeurs/axe des barres, lisibilité après resize sans changement de géométrie,
  KPI de session, mAP50 à la bonne époque, navigation FAQ et mouvement réduit.
- **45 tests Python ciblés réussis** : API, moteur ONNX et CORS, dont tests B2
  réels sur CPU. Ce n'est pas une réexécution de toute la suite scientifique.
- Build Vite réussi : JS 419,79 Ko (134,51 Ko gzip), CSS 61,80 Ko (12,83 Ko gzip).
  Ces tailles observées incluent les fondations existantes et Motion.
- Vérification HTTP réelle avec le client `src/api.js` : santé/metadata/predict
  HTTP 200, un seul POST `/predict` dans le parcours normal ; secours PNG vérifié
  dans un test distinct explicitement demandé. CORS local accepté, origine
  externe refusée. Frontend Vite HTTP 200. Preuve :
  `reports/application/redesign_v2/http_integration_with_png.json`.
- Image ID existante et modèle B2 inchangés après vérification SHA-256 ; aucune
  prédiction simulée utilisée dans ce contrôle. Les fixtures synthétiques restent
  exclusivement dans les tests.

## Limite de revue visuelle et contrôle avant soutenance

Le host de contrôle navigateur est indisponible. **Aucune capture V2 n'a été
produite et aucune validation pixel n'est déclarée.** Les anciens tests de
requêtes média à 375, 768, 1280 et 1440 px passent, mais jsdom ne calcule pas
le layout. Ils ne prouvent pas l'absence de débordement horizontal ou la
fluidité visuelle. Les graphiques redimensionnent leurs textes et les grilles
ont des règles pour ces largeurs ; cela reste à examiner dans Chrome/Edge.

Checklist manuelle : ouvrir chaque vue aux quatre largeurs, contrôler scroll
horizontal, focus/Tab/Shift+Tab/Escape, sidebar repliée et réouverte rapidement,
contraste et lisibilité des axes, apparition des états, et préférence système
de mouvement réduit. Importer une JPEG tournée et une image miroir EXIF,
comparer Originale/Détections, vérifier que les boîtes suivent exactement la
photo et qu'un changement de vue ne déclenche pas un POST supplémentaire.
Les tests synthétiques EXIF et SVG passent ; le décodage EXIF natif navigateur
n'a pas été revérifié dans cette tâche.

## Commandes PowerShell

Depuis la racine, terminal backend (environnement existant) :

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Dans un second terminal :

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
# Ouvrir http://127.0.0.1:5173/#/overview
```

Vérifications :

```powershell
# Depuis frontend/
npm.cmd test
npm.cmd run build
# Serveurs déjà lancés ; choisir un nom de rapport encore inexistant.
npm.cmd run test:integration -- --report ../reports/application/redesign_v2/verification_manuelle_01.json --check-fallback
# Depuis la racine
.\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_onnx_engine tests.test_cors -v
```

Les serveurs existants ont été réutilisés ; aucune instance supplémentaire ni
arrêt de processus utilisateur. L'étape suivante proposée est uniquement la
revue visuelle humaine, sans démarrer modèle, DVC, Docker ou CI.
