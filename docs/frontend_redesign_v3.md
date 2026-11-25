# RoadGuard-OOD — Refonte V3

## Résultat et périmètre

Le frontend React/Vite existant est conservé. V3 remplace le thème produit,
fait du Dashboard la page d'entrée sans hash et retire les slogans. Les six
destinations sont Dashboard, Analyse routière, Expériences, Modèle IA,
Aide/FAQ et À propos. `#/analysis` reste un lien direct vers l'analyse.

La sidebar est désormais foncée (#123D43), sans regroupements, avec logo clair,
icônes Lucide, état actif bleu, mode réduit avec infobulles au focus/survol et
dialogue mobile accessible. Le contenu emploie #F8FAFC, panneaux blancs,
texte #172B4D, bleu #2563EB et cyan. Les espacements principaux suivent 8 px,
les rayons 12 px. Les pages ont des titres techniques de taille harmonisée.
`light.css` a été réorganisé plutôt que complété par une quatrième couche CSS.

La nouvelle dépendance directe est **lucide-react 1.77.0**, version fixée.
Motion 14.14.0 reste la dépendance d'animation déjà présente. Aucune dépendance
de graphiques ou migration Tailwind n'est nécessaire pour ces visualisations.
Les imports d'icônes sont nommés, conformément au
[guide Lucide React](https://lucide.dev/guide/react).

## Écrans et interactions implémentées

- **Dashboard** : quatre KPI de configuration/historique, barres interactives,
  moteur et provenance, courbe B2 observée, résultat et temps de session,
  répartition des classes et pipeline applicatif. Aucun volume de production.
- **Analyse** : import compact, vraies requêtes existantes, image centrale,
  zoom 100–400 %, déplacement à la souris/tactile ou par flèches clavier,
  réinitialisation, curseur avant/après local et panneau de détections.
  Les contrôles de comparaison sont désactivés pour le secours PNG serveur.
- **Expériences** : barres B0–B3, tableau scientifique, choix des courbes et des
  runs, inspection d'une époque par survol ou curseur clavier. mAP50, mAP50–95,
  box loss et cls loss train/validation sont disponibles. Une vérification
  MLflow est déclenchée uniquement par le bouton ; un échec, notamment CORS,
  reste « non confirmé ». Aucun changement de MLflow ou de son registre.
- **Modèle** : configuration réelle, artefact, empreinte, mapping et limites.
- **Aide** : accordéons contrôlés et animés, formats, classes, scores, ID/OOD,
  défauts manqués, erreurs et absence de détection.
- **À propos** : projet, domaines géographiques, architecture, MLflow et limites.

L'animation des pages/KPI/résultats dure 300 ms, la grille de sidebar 300 ms,
les accordéons 250 ms et les graphiques 350 ms. Les contrôles restent immédiats.
Les points de traitement sont indéterminés et visibles uniquement pendant
une requête réelle, sans pourcentage inventé. `prefers-reduced-motion` supprime
les mouvements et transitions. Référence :
[gestes et interactions Motion](https://motion.dev/docs/react-gestures).

Le visualiseur applique une transformation unique à l'image **et** aux boîtes.
Il conserve les coordonnées xyxy d'origine et n'anime pas leurs valeurs.
Le curseur avant/après recadre une couche locale, sans relancer `/predict`.
La navigation conserve fichier/résultat et ne reconnecte pas automatiquement.
L'orientation, le client API et `DetectionPreview.jsx` sont inchangés.

## Sources scientifiques

`experiments.json` reste intact. Les barres et le tableau reprennent :

| Run | Maximum mAP50–95 val ID | mAP50 à la même époque | Époque |
|---|---:|---:|---:|
| B0 | 17,778 % | 41,308 % | 50 |
| B1 | 18,303 % | 41,789 % | 50 |
| B2 | 21,214 % | 48,208 % | 49 |
| B3 | 21,518 % | 47,146 % | 48 |

Il s'agit de maxima **journalisés sur validation ID**, pas d'une réévaluation
des checkpoints, ni de tracking en direct. B3 dépasse B2 de 0,304 point de
pourcentage (0,00304 sur l'échelle 0–1), sous le seuil de promotion de 1 point
(0,010). Le champion de démonstration reste B2. Czech ne sélectionne aucun modèle.

`scripts/export-learning-history.mjs` lit les quatre results.csv locaux,
vérifie leurs SHA-256 contre l'instantané existant et exige les époques 1 à 50.
Il produit `src/data/learning-history.json` : **200 lignes réellement observées**.
Ce fichier est reproductible octet pour octet ; une deuxième exécution accepte
un résultat identique et refuse d'écraser une extraction différente.
Il ne modifie ni CSV, ni modèle, ni tracking.

Les traits relient les observations sans lissage. Aucun point intermédiaire
n'est enregistré ou présenté comme mesuré. Le détail d'une époque affiche
exactement sa ligne du CSV. Les pertes ne sont pas des pourcentages.
Les métriques par classe de validation ne sont pas ajoutées : les historiques
utilisés contiennent les métriques globales. Les résultats test/OOD ne sont
pas substitués aux résultats de validation.

Les KPI actifs viennent de metadata ; les KPI de session et le donut viennent
du seul résultat courant. Une session absente est indisponible, pas égale à
zéro. Le temps API inclut pré/post-traitement, hors upload ; il ne mesure pas
la latence de bout en bout. Aucun historique utilisateur persistant.

## Validation et limites

Preuves dans `reports/application/redesign_v3/` : état initial SHA-256,
contrôle HTTP réel et bilan final avec inventaire des fichiers.

- 60 tests React réussis : 51 scénarios précédents conservés et 9 nouveaux.
  Les attentes de titres, de destination par défaut et de FAQ ont été adaptées
  aux changements V3 demandés ; les assertions sur le parcours d'analyse,
  EXIF, requête unique, erreurs et géométrie n'ont pas été supprimées.
- 45 tests Python ciblés API/ONNX/CORS réussis, dont B2 réel sur CPU.
  La suite scientifique complète n'a pas été relancée.
- Build Vite réussi. Taille finale exacte et empreintes dans validation.json.
- Contrôle HTTP réel via le même client `api.js` : santé, metadata et predict
  200, un POST predict normalement ; test PNG distinct, lui aussi 200.
  Image ID inchangée et empreinte B2 conforme. Aucun mock en production.
- Vérification des quatre CSV et des 200 époques ; fichiers backend, MLflow,
  modèle et sidecar B2, client API, décodage, géométrie SVG, snapshot historique
  et cinq logos préservés par SHA-256.

Les tests jsdom signalent trois avertissements `Window.scrollTo not implemented`.
Ils ne sont pas des échecs, mais rappellent que cet environnement ne vérifie
pas un défilement natif. Les simulations de requêtes média 375, 768, 1280 et
1440 px passent ; ce ne sont pas des mesures du layout.

**Revue visuelle bloquée :** le host de contrôle navigateur est indisponible et
la demande d'accès à Chrome a expiré. Aucune capture V3, preuve navigateur des
animations, vérification pixel des espacements/débordements, ni nouvelle
validation EXIF native n'est disponible. Le dossier de pièce jointe ne
contenait que le texte de mission, sans les captures évoquées. Les critères
d'acceptation visuels restent à valider humainement. Aucun contournement par
un navigateur caché ou un autre protocole d'automatisation n'a été tenté.

Avant la soutenance, vérifier dans Chrome/Edge les six pages à chaque largeur,
les transitions sidebar/pages/FAQ, les infobulles au clavier, le mouvement réduit,
les axes, le zoom/pan tactile, le curseur avant/après, l'EXIF tourné/miroir,
les fichiers invalides, les états hors ligne et zéro détection. Vérifier une
seule requête predict lors d'une analyse normale. Le tableau comparatif peut
défiler localement sur un écran étroit ; le document ne doit pas déborder.

## PowerShell

Serveurs existants : ne pas lancer de doublon sur les mêmes ports. Sinon,
depuis la racine, terminal backend :

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Terminal frontend :

```powershell
Set-Location frontend
# Après récupération sur une autre machine : npm.cmd ci
npm.cmd run dev
# Ouvrir http://127.0.0.1:5173/#/overview
```

Vérifications reproductibles :

```powershell
# Depuis frontend/
node scripts/export-learning-history.mjs
npm.cmd test
npm.cmd run build
# Serveurs lancés ; employer un NOUVEAU nom de rapport.
npm.cmd run test:integration -- --report ../reports/application/redesign_v3/verification_02.json --check-fallback

# Depuis la racine
.\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_onnx_engine tests.test_cors -v
```

Aucun entraînement, changement des données/poids, DVC, Docker, CI, commit ou
push. L'étape proposée est la validation visuelle humaine de cette V3.
