# Étape 3 — React connecté à B2 ONNX

## Périmètre livré

Aucun frontend n'existait. Une application **React + Vite en JavaScript** a été
créée dans `frontend/`, en réutilisant les routes et les schémas Pydantic 1.0.
Les seules modifications backend sont la configuration CORS dans `config.py`
et son middleware dans `main.py`. Aucune nouvelle route, aucun changement de
poids, d'inférence, de dataset ou de split.

Node local : **24.13.1** ; npm **11.8.0**. Dépendances directes épinglées :
React/React DOM **19.3.1**. Outils de développement : Vite **8.3.8**,
plugin React **6.3.0**, Vitest **5.1.1**, jsdom **29.1.1**, Testing Library
React **16.3.3**, jest-dom **8.0.0**, user-event **14.6.13**.
`package-lock.json` permet une installation reproductible avec `npm.cmd ci`.
Aucune bibliothèque de routage, gestionnaire d'état, framework CSS ou dépendance
de service supplémentaire. Prettier a été utilisé ponctuellement, sans ajout
aux dépendances du projet. Aucun package Python supplémentaire.

## Organisation

```text
frontend/
  package.json / package-lock.json
  index.html / vite.config.js
  src/
    api.js                   URL, FormData, annulation, délais et contrat API
    images.js                contrôles fichier et aperçu orienté en mémoire
    App.jsx / main.jsx       état de l'application et entrée React
    styles.css               desktop/mobile, focus et mouvement réduit
    components/
      Icon.jsx
      DetectionPreview.jsx   image + boîtes SVG en coordonnées originales
      ModelPanel.jsx         métadonnées réellement renvoyées par l'API
      Results.jsx            nombre, scores, temps et tableau xyxy
    *.test.js / *.test.jsx
    test/                    fixtures explicitement SYNTHETIC, jamais importées en production
  scripts/check-integration.mjs
```

`frontend/node_modules/`, `frontend/dist/` et `frontend/coverage/` sont ignorés
dans Git. Les sources et le lockfile restent versionnables. Aucun commit/push.

## Parcours utilisateur et données affichées

- En-tête RoadGuard-OOD, état de connexion et version du modèle obtenue de l'API.
  YOLO11n est identifié comme **architecture du projet**, pas comme un champ
  inventé dans la réponse metadata, qui n'en contient pas.
- Import par bouton ou glisser-déposer ; un seul JPEG/PNG. Limites tirées des
  métadonnées, avec valeurs initiales identiques au contrat existant : 10 Mio,
  20 millions de pixels. Contrôles de type/taille puis décodage navigateur ;
  le backend conserve ses validations indépendantes.
- Aperçu, bouton d'analyse, indicateur d'attente, contrôles désactivés pendant
  les opérations et messages accessibles.
- Résultats uniquement après une réponse réelle valide : classes D00/D10/D20/D40,
  scores, xyxy, `inference_ms`, nombre de détections, version. Le tableau arrondit
  les coordonnées à une décimale ; le SVG utilise les valeurs JSON non arrondies.
- Aucune détection au seuil retourné n'est pas présentée comme une preuve
  d'absence de dégradation. Sans résultat, aucun compteur fictif n'est affiché.
- Métadonnées : version, moteur, disponibilité, nom du fichier, seuil, classes
  et SHA-256. Aucun champ d'architecture, opset, mAP ou latence prétendument reçu
  du serveur n'a été ajouté au contrat.
- États distincts : connexion en cours, backend hors ligne, modèle non chargé,
  moteur simulé refusé, fichier invalide, analyse en cours, résultat vide,
  résultat positif et erreur serveur. Un backend `mock` ne permet pas d'analyser.

## Requêtes, orientation et boîtes

Au chargement : un `GET /health` et un `GET /model/metadata`, pas de polling.
L'utilisateur peut actualiser explicitement. L'analyse normale effectue **un
seul `POST /predict`**, avec le fichier d'origine dans `FormData('file')`.
Le navigateur produit lui-même le Content-Type multipart et sa boundary.
Aucun retry automatique d'inférence, aucune donnée de démonstration de secours.
Les délais/annulations HTTP et les erreurs JSON structurées sont gérés dans
`api.js` ; une configuration invalide est affichée comme une erreur, pas comme
un résultat ou une page blanche.

`createImageBitmap(file, { imageOrientation: 'from-image' })` prépare un aperçu
orienté, converti en PNG **uniquement en mémoire** via canvas. Cet aperçu évite
d'appliquer une seconde fois l'EXIF lorsque l'image est insérée dans le SVG.
Le fichier téléversé reste l'original, sans réencodage ni écriture disque.
Les dimensions de l'aperçu sont comparées à `prediction.image.width/height`.

Les boîtes sont dans le même `viewBox` SVG que l'image, sans resize direct ou
recalcul de letterbox côté client. Elles suivent les proportions de l'image
quand la fenêtre change de taille ; couleurs différentes par classe,
étiquettes et scores. Les traits et étiquettes restent lisibles à l'échelle
de l'aperçu via ResizeObserver. Les URL blob sont libérées au remplacement
d'une image et au démontage ; les ImageBitmap sont fermés.

Si les dimensions orientées ne correspondent pas, **aucune boîte JSON n'est
superposée à tort**. Un bouton explicite propose `/predict/visualize` : il
déclenche alors une seconde inférence, annoncée, et vérifie type PNG, backend,
version, système de coordonnées et nombre de détections. Ce recours n'est
jamais automatique dans le parcours normal.

Limite : la présence de createImageBitmap et la cohérence dimensionnelle sont
contrôlées ; le comportement natif des orientations miroir/180° dans chaque
navigateur reste à vérifier visuellement. Sans décodage compatible, l'application
signale la limite au lieu de montrer des boîtes potentiellement mal alignées.

## Démarrage PowerShell

Terminal 1, depuis la racine :

```powershell
$env:MODEL_VERSION = "B2"
$env:MODEL_PATH = "artifacts/roadguard_B2_onnx/B2_best.onnx"
$env:CORS_ALLOW_ORIGINS = "http://127.0.0.1:5173,http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2, depuis la racine :

```powershell
Set-Location frontend
# Sur un poste vierge : npm.cmd ci
$env:VITE_API_BASE_URL = "http://127.0.0.1:8000"
npm.cmd run dev
```

Ouvrir `http://127.0.0.1:5173`. Vite est lié à loopback et utilise strictement
le port 5173 ; pas de bascule silencieuse vers une origine CORS non autorisée.

`VITE_API_BASE_URL` est une URL publique intégrée par Vite au code client.
Elle ne doit contenir aucun secret ou identifiant. Redémarrer Vite après un
changement ; pour un build, définir la variable **avant** `npm.cmd run build`.
Le défaut est `http://127.0.0.1:8000`.

```powershell
# Dans frontend/
npm.cmd test
npm.cmd run build
# Pour tester le build à la place du dev server, sur le même port :
npm.cmd run preview
```

Ne pas lancer dev et preview simultanément sur 5173. Pour un autre port,
configurer l'origine correspondante dans `CORS_ALLOW_ORIGINS` avant de
redémarrer FastAPI. Cette tranche n'autorise que des origines loopback HTTP(S)
explicites : `localhost`, `127.0.0.1`, `::1`. Wildcard, hôtes externes,
identifiants, chemins, requêtes et fragments sont refusés. Une liste vide
désactive les origines autorisées.

Credentials CORS désactivés, méthodes GET/POST seulement ; les quatre en-têtes
du PNG sont exposés pour vérifier la provenance du recours serveur. CORS n'est
pas un mécanisme d'authentification ou une barrière aux clients non navigateur.
Une configuration d'hébergement public sera une étape distincte ; aucun `*`
n'est prévu en production.

## Vérifications exécutées et portée des preuves

### Tests simulés de composants et service HTTP

**27 tests frontend réussis** dans trois fichiers Vitest, avec jsdom. Les
réponses HTTP, décodeurs et canvas de ces tests sont explicitement synthétiques.
Couverture : chargement, URL API, FormData original, absence de faux résultats,
validation de fichier, import/drop, résultats et scores, cas vide, backend
indisponible, modèle absent/simulé, erreurs, timeout, annulation, quatre couleurs
de classes, géométrie SVG, libération des URL et recours explicite au PNG.

Build React exécuté avec succès : JS environ **245,45 Ko** (76,97 Ko gzip),
CSS **18,32 Ko** (4,89 Ko gzip). Ces tailles sont celles du build observé,
pas des objectifs de performance garantis.

Les **216 tests Python historiques sont préservés**, avec quatre tests CORS
supplémentaires. Les nouveaux tests vérifient origines locales/configurées,
refus de wildcard et origine externe, et en-têtes de provenance exposés.
Dernière suite complète exécutée : **220 tests réussis en 162,451 s**, aucun
échec ni test ignoré. `pip check` est conforme.

### Intégration HTTP réelle — sans mock

FastAPI B2 et Vite ont été lancés localement. Le script Node utilise le **même
client API `src/api.js`** que React, avec fetch réel et contrôle explicite des
en-têtes CORS (Node n'applique pas lui-même les règles du navigateur).

```powershell
# Dans frontend/, les deux serveurs doivent tourner.
npm.cmd run test:integration
# Pour reproduire après une preuve déjà existante, choisir un NOUVEAU rapport :
npm.cmd run test:integration -- --report ../reports/application/frontend_step3/nouvelle_verification.json --check-fallback
```

Preuves réelles conservées, sans écraser les précédentes :

- `reports/application/frontend_step3/http_integration.json` : GET santé et
  metadata 200, un POST predict 200, aucune requête visualize, frontend HTML
  accessible, preflight local 200 et origine externe refusée à 400.
- `reports/application/frontend_step3/http_integration_with_png.json` : même
  parcours normal, plus un **test distinct explicite** du PNG serveur et de ses
  en-têtes CORS exposés. La seconde inférence appartient à ce test du recours,
  pas au parcours normal de l'interface.

Image utilisée : `India_007789`, déjà présente dans la validation ID et la revue
visuelle historique. Son SHA reste
`25f7931ade8e600ca6c6063552e147b674a4a8c8e5a4ac836c84a5df394e4add`.
Le SHA B2 reçu de metadata correspond à
`741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3`.
Une D40 a réellement été retournée, score **0,5542525053** ; ce n'est pas une
mesure de précision ou de robustesse. Aucun modèle ou fichier source modifié.

### Limite de validation visuelle

Le contrôle navigateur a été tenté avec le skill computer-use. Le host Browser
Use était indisponible et l'autorisation d'accès à Chrome a expiré. **Aucune
validation visuelle native Chrome/mobile, ni test EXIF natif navigateur, n'est
donc annoncé comme réussi.** Les tests SVG/jsdom et HTTP réels sont distincts.

Avant la démonstration : ouvrir l'application sur Chrome/Edge, importer une
photo, comparer originale/détections, redimensionner à 390 et 1440 pixels,
contrôler une photo EXIF tournée et une miroir, puis les états hors ligne et
sans détection. Cette revue manuelle est la prochaine amélioration recommandée,
avec le protocole de parité PyTorch/ONNX déjà documenté à l'étape 2.

Pas de MLflow, DVC, Docker, nouvelle expérience Deep Learning ou déploiement
public à cette étape. La parité PyTorch/ONNX et la robustesse OOD restent non
validées.

Références techniques : [Vite](https://vite.dev/guide/),
[variables d'environnement](https://vite.dev/guide/env-and-mode),
[orientation createImageBitmap](https://developer.mozilla.org/en-US/docs/Web/API/Window/createImageBitmap),
[CORS FastAPI](https://fastapi.tiangolo.com/tutorial/cors/).
