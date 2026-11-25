# Identité vectorielle RoadGuard-OOD

Dessin original créé pour ce projet : route bleu nuit en perspective, fissure
blanche, loupe bleu électrique et triangle d'alerte. Les coins teal rappellent
la détection visuelle. Aucun logo ou pictogramme tiers importé.

- `logo-light.svg` : nom complet pour surfaces claires.
- `logo-dark.svg` : nom complet pour surfaces foncées.
- Les logos complets ont un viewBox 276×146, avec symbole au-dessus du nom.
- `symbol-light.svg` / `symbol-dark.svg` : symbole seul, viewBox 100×90.
- `favicon.svg` : dessin simplifié, viewBox 32×32, sans petit texte.

Les SVG ont un fond transparent. Les wordmarks utilisent les polices système
Segoe UI/Arial, sans font embarquée ni téléchargement. Le symbole ne dépend
d'aucune police et reste indépendant de la taille de texte du nom.

La géométrie actuelle est conservée dans `scripts/create-premium-brand.mjs`.
Ce générateur refuse d'écraser les fichiers sans l'option explicite `--replace`.
Le générateur initial `scripts/create-brand.mjs` est conservé comme historique.
Les SVG livrés sont
les assets utilisés par l'application ; il n'est pas nécessaire de les générer
au démarrage ou au build. Les cinq téléchargements de la vue À propos pointent
vers ces vrais fichiers locaux.

La finition V4 conserve ces cinq SVG à l'identique. `AnimatedLogo` garde la route
et la fissure fixes ; seule la loupe inspecte en boucle de 7 s, avec reflet cyan,
illumination de l'alerte et pause. Le reflet est un élément décoratif ajouté à
la copie inline, sans changer les fichiers statiques. `prefers-reduced-motion`
désactive les mouvements via `premium.css`.
