# Finition premium V4 — Analyse et Expériences

## Réalisé

La structure de l'application, les six destinations et les états existants sont
conservés. Aucun ajout de dépendance, de données de production ou de page.

### Lumière et logo

- `AmbientLight.jsx` dessine deux rubans SVG par couche, derrière le contenu et
  dans la sidebar. Gradients cyan/bleu et halos fixes, déplacements par `transform`
  et variations d'`opacity` en aller-retour sur 10 à 16 secondes. Ces animations
  CSS démarrent automatiquement et tournent sans interaction ni minuteur JS.
- Les couches sont non interactives, non focalisables, masquées aux technologies
  d'assistance et découpées dans leurs propres limites. Elles ne recouvrent pas
  l'image ni les graphiques opaques et ne transforment pas leurs coordonnées.
- L'indicateur de navigation existant conserve son déplacement Motion ; un
  balayage lumineux de 700 ms se relance au changement de destination. Halo actif
  et survol sont renforcés sans ajouter de navigation ou de notification fictive.
- **Les cinq SVG statiques du logo sont inchangés**, vérifiés par SHA-256. Dans
  la version inline, seule la loupe se déplace sur un cycle de 7 secondes, inspecte
  la fissure, puis revient et marque une pause. La route et la fissure restent
  fixes. Un reflet cyan décoratif s'ajoute à cette copie inline ; l'alerte varie
  doucement en luminosité. Les versions téléchargeables et le favicon restent
  statiques et utilisables.
- `prefers-reduced-motion` supprime ces boucles et le balayage, masque le reflet
  d'inspection et désactive les déplacements de survol. Les animations ne sont
  pas présentées comme un suivi de traitement ou un indicateur scientifique.

### Analyse routière

Le résumé conserve les valeurs de la réponse API, le donut, l'image, les dimensions
orientées et le modèle réel. Fond bleu très clair, cartes compactes et bordures
fines sont harmonisés avec la première référence.

Le nom de fichier, **Changer l'image** et **Comparer avant / après** sont réunis
dans la barre supérieure du visualiseur. Le premier bouton est clair avec bordure
bleue, le second bleu électrique ; ils possèdent un retour de survol et un état
pressé. Le déplacement utilise le composant `ImageViewport` existant, sans nouveau
state de comparaison et sans nouvelle requête de prédiction.

Zoom, glissement, clavier, curseur avant/après, Originale/Détections, PNG serveur,
erreurs et conservation des résultats restent présents. Les protections désactivant
la comparaison lorsque les boîtes sont cachées ou qu'un PNG est utilisé subsistent.
`DetectionPreview.jsx`, `images.js` et `api.js` sont inchangés.

### Expériences

Les deux graphiques sont côte à côte sur grand écran ; tableau et contexte
scientifique sont alignés au-dessous, suivis des quatre cartes sur une ligne
desktop. En écran plus étroit, les sections et les cartes se réorganisent.

- B0 bleu gris pastel ; B1 menthe ; B2 bleu clair avec bordure champion ; B3 lavande.
- Apparition progressive existante, déplacement de survol de 4 px, bordures
  lumineuses et transition d'ombre. Pas de boucle permanente sur les cartes.
- Les couleurs des courbes et barres utilisent une palette commune aux quatre
  expériences. Les données, calculs et coordonnées des courbes restent inchangés.
- Métrique sélectionnable, quatre cases à cocher, curseur des 50 époques, valeurs
  précises, nombre d'images, pays, hsv_v, seed, statuts, provenance et accès MLflow
  existants sont conservés. Les scores des cartes restent explicitement sur
  l'échelle 0–1 ; graphiques et tableau utilisent les pourcentages annoncés.
- B2 conserve le statut Champion ; B3 demeure Challenger archivé. B4 n'est pas
  ajouté artificiellement. Les courbes ne sont ni lissées ni remplacées par les
  courbes illustratives de la maquette.

Les fichiers des pages Dashboard, Modèle IA, Aide et À propos ne sont pas modifiés.
Ils profitent uniquement des effets communs et de la palette scientifique cohérente.

## Vérifications réellement effectuées

- **76 tests React réussis, 12 fichiers**, dont quatre nouveaux tests V4. Aucun
  échec. Journal : `vitest_final.txt`.
- Nouveaux scénarios : couches décoratives et identifiants SVG uniques ; boutons
  réunis dans le visualiseur ; comparaison/zoom/coordonnées inchangés ; refus de
  comparaison dans les états non compatibles ; informations et contrôles des
  quatre expériences préservés. Les données simulées sont marquées SYNTHETIC.
- **Build Vite réussi** : JS 503 700 octets, CSS 84 829 octets. Aucun paquet ajouté.
- **HTTP réel B2 ONNX CPU réussi** via le client frontend existant : health,
  metadata et predict 200 ; une requête predict normale et zéro appel PNG
  automatique. Le fallback PNG a été contrôlé séparément avec succès. Preuve :
  `reports/application/premium_v4/http_integration.json`.
- Le contrôle ID a retourné une détection D40 et environ 385,4 ms de temps moteur.
  Il s'agit d'une mesure ponctuelle, pas d'un benchmark de vitesse ou d'exactitude.
- `before_sha256.json` / `preservation_check.json` vérifient que les changements
  concernent le frontend : backend, modèles, code MLflow et B4 contrôlés sont
  préservés. Les JSON historiques, les cinq SVG statiques, les pages hors périmètre
  et les fichiers de dépendances sont inchangés.

## Ce qui n'a pas pu être vérifié

Le host d'accès navigateur est toujours indisponible. **Pas de capture, de mesure
réelle de débordement ni de lecture visuelle des animations** effectuée pour V4.
Les animations sont implémentées dans le CSS/SVG livré et incluses dans le build ;
leur exécution visible et la fidélité aux maquettes restent à confirmer dans un
navigateur natif. Aucun résultat de rendu n'est inventé.

Les simulations responsive existantes 375, 768, 1280 et 1440 px valident la logique
de navigation dans jsdom, pas les pixels du layout. Les contrôles de mouvements
réduits existants restent verts ; le rendu CSS réel de cette préférence et les
performances de composition restent à observer. Aucun FPS n'est annoncé.

Avertissements non bloquants : bundle JS supérieur à 500 ko ; messages préexistants
`Window.scrollTo()` non implémenté dans jsdom. La suite Python n'a pas été relancée,
le backend étant inchangé. Aucun entraînement, action Kaggle, changement de poids,
modification du registre MLflow, commit ou push.

## Fichiers

Modifiés : `src/App.jsx`, `src/premium.css`, `src/presentation.js`,
`src/components/{AnimatedLogo,Sidebar,Icon,ImageViewport,LearningChart,charts}.jsx`,
`src/pages/Experiments.jsx` et `public/brand/README.md`.

Créés : `src/components/AmbientLight.jsx`, `src/PremiumV4.test.jsx`, ce dossier
de validation et le rapport HTTP mentionné ci-dessus. `dist/` contient les sorties
générées du build. La finition précédente est conservée dans son dossier de preuves.

## Visualiser et reproduire

Les serveurs étaient déjà disponibles sur 5173 et 8000. Ouvrir :

- `http://127.0.0.1:5173/#/analysis` : importer une image pour afficher le résumé réel.
- `http://127.0.0.1:5173/#/experiments` : comparer les quatre historiques archivés.

```powershell
Set-Location frontend
npm.cmd test
npm.cmd run build
# Seulement si le serveur frontend n'est pas déjà actif :
npm.cmd run dev
# Rapport nouveau obligatoire pour un autre contrôle HTTP :
npm.cmd run test:integration -- --report ../reports/application/premium_v4/verification_02.json --check-fallback
```

Validation humaine restante : observer au moins deux cycles de la loupe et un
aller-retour des reflets, naviguer entre les deux pages, ouvrir/rétracter la sidebar,
vérifier clavier, version mobile et préférence de mouvements réduits, comparer les
images et inspecter les quatre cartes sans perdre leurs détails scientifiques.
