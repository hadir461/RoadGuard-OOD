# RoadGuard Intelligence — refonte visuelle de la console

## Périmètre et protection de l'existant

Le frontend React/Vite JavaScript a été **fait évoluer**, avec ses états,
requêtes et composants existants. Les fichiers locaux non commités sont
préservés ; aucun reset, commit ou push. Le backend, les routes, les schémas,
les poids, les datasets et MLflow ne sont pas modifiés.

Une empreinte avant intervention est conservée dans
`reports/application/ui_premium/before_sha256.json`. Les empreintes de
`src/api/*.py`, `src/mlops/*.py`, du B2 ONNX et de sa provenance sont recomparées
à la fin. `api.js`, `images.js`, les trois fichiers de tests frontend initiaux,
`package.json` et `package-lock.json` restent identiques.

## Direction visuelle et architecture CSS

Identité : **RoadGuard Intelligence — Operations Console**. Navigation latérale
sur grand écran, en-tête compact avec connexion et version réelles, typographie
Segoe UI Variable/Segoe UI avec accent éditorial Georgia dans le titre. Polices
locales, aucune requête vers un fournisseur de fonts.

| Jeton | Valeur | Usage |
|---|---|---|
| `--ink` | `#102F32` | Rail, panneau modèle, texte principal |
| `--green` | `#187963` | Action principale, étape active, accents |
| `--paper` | `#F4F7F5` | Fond de travail |
| `--line` | `#DCE9E5` | Séparateurs et bordures |
| `--muted` | `#5B7070` | Texte secondaire |
| `--amber` | `#E69B58` | Réserve d'accent du thème |

Les couleurs D00/D10/D20/D40 restent **celles de `api.js`**, partagées entre
boîtes, légendes et détails. Les classes sont toujours nommées, sans dépendre
uniquement de leur couleur. Rayons de 8–16 px, bordures fines, pas de glassmorphism,
de fond animé ou de photographie de démonstration inventée.

`styles.css` conserve les fondations éprouvées. `console.css`, importé après
celles-ci, regroupe les jetons et adaptations de la nouvelle console sous
`.app-shell`. Les règles responsive sont regroupées dans ce fichier :

- grand écran : image à gauche, résultats puis modèle à droite ;
- sous 980 px : suppression du rail, image en pleine largeur ; les deux panneaux
  secondaires peuvent partager la ligne ;
- sous 600 px : pile image → résultats → modèle, commandes tactiles agrandies,
  nom du fichier repliable et empreinte pouvant revenir à la ligne ;
- SVG et PNG conservent leurs proportions ; aucun recadrage de l'image source.

Cibles de conception : 1440, 1280, 768 et 375 px. **Ces dimensions n'ont pas été
validées par un moteur de rendu navigateur accessible dans cette intervention.**
Le respect visuel des débordements et de la lisibilité doit encore être contrôlé
aux quatre formats ; les tests DOM ne constituent pas cette preuve.

## Choix de bibliothèques

**Aucune dépendance ajoutée**, aucun changement de lockfile ou de version React.

- [Tailwind CSS v4 avec Vite](https://tailwindcss.com/docs/installation/using-vite)
  a été étudié : son intégration ajouterait un plugin et une couche de styles
  alors que les composants actuels disposent déjà de règles testées. Les jetons
  CSS et la grille native suffisent à ce périmètre, sans migration des composants.
- [Motion for React et accessibilité](https://motion.dev/docs/react-accessibility)
  a été étudié : les transitions nécessaires sont des changements de couleur,
  de bordure et une apparition de panneau. CSS suffit ; aucune dépendance Motion.
- L'iconographie SVG existante est homogène ; quelques pictogrammes ont été
  ajoutés dans `Icon.jsx`, donc pas de besoin de lucide-react ou shadcn/ui.
- Prettier 3.10.1 déjà présent dans le cache local a servi à formater les fichiers
  modifiés. Il n'a pas été ajouté au projet. Une recherche npm hors ligne n'a
  pas trouvé ses métadonnées ; le binaire local existant a ensuite été utilisé,
  sans téléchargement.

## Parcours et interactions

Le parcours visible **Importer / Analyser / Explorer** reflète l'état réel :
image préparée, réponse d'inférence reçue. Aucun compteur ou temps fictif avant
la réponse. Les noms descriptifs des classes sont uniquement des libellés de
présentation dans `presentation.js` ; le contrat IDs/noms reste dans `api.js`.

Les résultats sont placés à proximité de l'image sur desktop. Une détection
peut être ouverte ou refermée par un bouton accessible (`aria-expanded`,
`aria-controls`) ; son rectangle est alors mis en évidence. Les coordonnées
restent dans le DOM sous un panneau masqué, disponible à l'ouverture. Cette
interaction, ainsi que la bascule Originale/Détections, **ne déclenche aucune
requête**. Le premier détail est ouvert après analyse. « Nouvelle analyse »
est un nouveau clic explicite, donc une nouvelle requête volontaire.

Le panneau modèle conserve version, architecture du projet, état réel, artefact,
seuil de confiance retourné par l'API, classes et empreinte. Configuration et
SHA sont accessibles par disclosures HTML natifs, sans encombrer la vue initiale.
Aucune donnée MLflow, mAP ou statistique de production n'est ajoutée.

Le traitement EXIF et la validation des fichiers sont inchangés : fichier
original dans FormData, aperçu PNG orienté en mémoire, comparaison des dimensions
avec le serveur, annulation et libération des URL blob. Les coordonnées SVG
utilisent les valeurs JSON exactes dans le viewBox de l'image orientée. La
sélection change seulement le remplissage et le trait ; elle ne déplace pas la
boîte. Les détails numériques sont arrondis uniquement pour l'affichage.

Le parcours normal conserve **un seul `POST /predict` par analyse**. Le PNG de
`/predict/visualize` reste un secours explicite en cas de désaccord d'orientation,
avec seconde inférence annoncée, jamais un appel automatique.

L'absence de boîte ne garantit pas l'absence de dégradation. Les messages de
fichier invalide, connexion, backend simulé refusé, modèle absent et échec API
restent en place, ainsi que la réserve de robustesse hors domaine.

## Mouvement et accessibilité

Apparition en opacité du panneau de résultat : **180 ms**, sans translation.
Transitions courtes de boutons : 180 ms. Pas de ligne de scan en boucle, de
position de boîte animée ou de faux pourcentage de progression ; une analyse
en cours est annoncée par texte et icône. `prefers-reduced-motion: reduce`
supprime animations et transitions.

Lien d'évitement, titres hiérarchisés, états `status`/`alert`, zones `aria-busy`,
navigation par ancres réelles, focus visible et commandes sémantiques conservés.
Le focus des lignes de détection reste visible dans leur bordure. Le test de
redimensionnement vérifie le viewBox, la géométrie inchangée et l'adaptation de
la taille des étiquettes via ResizeObserver, sans simuler un véritable rendu CSS.

## Tests et intégration réellement exécutés

- **33 tests frontend réussis** : les 27 existants inchangés + 6 nouveaux tests
  couvrant étapes réelles, absence de compteurs fictifs, ouverture/sélection des
  détails au clavier, surbrillance SVG, bascules sans requête, nouvelle analyse
  explicite, changement d'image, disclosures et mise à l'échelle des étiquettes.
- **45 tests Python ciblés réussis** : `test_api`, `test_onnx_engine`, `test_cors`,
  dont les tests réels B2 déjà présents. Pas de nouvelle suite Python ajoutée ni
  annonce de réexécution de toute la suite dataset pendant cette refonte.
- **Build Vite réussi**, aucun package supplémentaire. Tailles exactes de la
  compilation finale consignées dans `reports/application/ui_premium/validation.json`.
- **HTTP réel réussi** via le client de l'application : GET santé/metadata 200,
  un POST predict 200 et aucune visualisation dans le parcours normal, frontend
  HTML accessible, origine locale autorisée et origine externe refusée.
- Recours PNG testé séparément, avec vérification des en-têtes et du nombre de
  détections. Rapport : `http_integration_with_png.json` dans le même dossier.

Image de vérification existante : India_007789, validation ID historique,
empreinte source inchangée. B2 retourne réellement une D40, confiance
**0,5542525053**, et des coordonnées vérifiées par le client. Il s'agit d'un
contrôle d'intégration, **pas d'une mesure de précision ou de robustesse**.
Le temps mesuré appartient à cette requête CPU, sans garantie de latence.

Les serveurs occupaient déjà 8000/5173 : les tentatives de second lancement ont
échoué proprement, puis les serveurs existants ont été réutilisés. Aucun processus
de l'utilisateur n'a été arrêté ou remplacé.

### Limite de revue visuelle

Tentative avec le workflow Sites local et computer-use : inventaire disponible,
mais `The browser access host is unavailable`, puis
`Computer Use was not approved to use Google Chrome`.
**Aucune capture desktop/mobile ni revue visuelle native n'a donc été obtenue.**
Ce refus n'a pas été contourné en pilotant le navigateur par un autre accès.

Un premier nouveau test supposait l'activation clavier native de `<summary>`
dans jsdom ; cette activation n'y est pas émulée. Le test vérifie désormais
l'élément natif et son ouverture par clic. L'activation clavier des boutons de
détection est testée séparément. Le comportement clavier natif des disclosures,
les rendus aux quatre largeurs et les EXIF miroir/180° restent à examiner dans
Chrome/Edge. Les règles CSS et les tests DOM ne sont pas une certification WCAG.

## Lancement et reproduction PowerShell

Depuis la racine, **si le backend n'est pas déjà actif** :

```powershell
$env:MODEL_VERSION = 'B2'
$env:MODEL_PATH = 'artifacts/roadguard_B2_onnx/B2_best.onnx'
& .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Dans un autre terminal, **si Vite n'est pas déjà actif** :

```powershell
Set-Location frontend
# Installation initiale seulement sur un poste sans node_modules : npm.cmd ci
$env:VITE_API_BASE_URL = 'http://127.0.0.1:8000'
npm.cmd run dev
```

Ouvrir **http://127.0.0.1:5173**. Le port reste strict ; pas de bascule silencieuse
qui casserait CORS. Les serveurs existants n'ont pas besoin d'être relancés pour
les changements source lorsque Vite fonctionne en développement.

```powershell
# Depuis frontend/
npm.cmd test
npm.cmd run build
# Avec les serveurs déjà démarrés : choisir un nouveau rapport.
npm.cmd run test:integration -- --report ../reports/application/ui_premium/http_recheck_01.json --check-fallback

# Depuis la racine
& .\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_onnx_engine tests.test_cors -v
```

Checklist de revue humaine restante : empty/upload/résultat aux quatre largeurs,
aucun débordement horizontal, nom de fichier long, ouverture SHA et coordonnées,
navigation clavier complète, mode mouvement réduit, image EXIF tournée/miroir,
alignement après resize, état API hors ligne, résultat vide et fallback PNG.
Arrêt après cette refonte ; aucune étape de déploiement ou MLOps n'est engagée.
