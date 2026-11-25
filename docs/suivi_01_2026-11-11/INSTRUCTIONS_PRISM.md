# Utiliser et modifier le rapport LaTeX

Le document à lire est `rapport_suivi_01.pdf`. Le document à **modifier** est `main.tex`, avec `references.bib` et le dossier `figures/`. Le PDF est compilé, il ne remplace pas les sources éditables.

## Contenu du dossier autonome

```text
main.tex                         Document principal
references.bib                   Douze références réellement utilisées
figures/
  classes_par_pays.pdf            Figure vectorielle utilisée par LaTeX
  classes_par_pays.png            Aperçu de la même figure
  classes_par_pays.csv            Instantané des comptes réels utilisés
  generer_figure.py               Régénération optionnelle, avec matplotlib
PLAN_ORAL_15_MIN.md               Oral réparti entre Nour et Hadir
QUESTIONS_PROF.md                 Quinze questions/réponses + questions à poser
VERIFICATIONS_ET_SOURCES.md       Sources, contrôles, limites et points à confirmer
preuves/                         Traces de tests, compilation et contrôle local
rapport_suivi_01.pdf              PDF de lecture
RoadGuard_OOD_suivi_01_Prism.zip   Archive autonome, à importer ou décompresser
```

Les fichiers de l'archive sont placés **directement à sa racine**, sans dossier parent supplémentaire. Aucun dataset, poids, secret ou binaire de compilation n'y figure.

## Import dans Prism

L'import effectif dans votre compte n'a pas été réalisé. La structure LaTeX est portable ; le nom exact de la commande d'import dépend de l'interface disponible.

1. Télécharger ou sélectionner `RoadGuard_OOD_suivi_01_Prism.zip`.
2. Dans votre espace Prism, créer un projet LaTeX ou utiliser l'import de projet proposé par votre interface. Si l'import ZIP est disponible, choisir cette archive.
3. Si seul l'ajout de fichiers est proposé, décompresser l'archive et ajouter au minimum **`main.tex`, `references.bib` et `figures/classes_par_pays.pdf`**, en conservant exactement ce chemin relatif. Ajouter les Markdown et preuves si vous souhaitez les consulter dans le même espace.
4. Définir **`main.tex` comme document principal**. Choisir **pdfLaTeX** si votre interface permet de sélectionner le moteur. Aucun shell-escape n'est nécessaire. La compilation locale de référence a été effectuée avec Tectonic/XeTeX ; la compilation native pdfLaTeX reste à confirmer dans Prism.
5. Compiler avec prise en charge BibTeX et réexécutions LaTeX. Les références utilisent `\cite{...}`, le style `unsrtnat` et `references.bib`. Si les citations affichent `[?]`, relancer le cycle bibliographique complet, pas seulement l'affichage du dernier PDF.
6. Vérifier les **11 pages attendues**. Des différences mineures de pagination sont possibles selon la version TeX. Vérifier en priorité les tableaux p. 2/7/9, les deux schémas p. 4/8 et le graphique p. 6. Ces numéros excluent la couverture.
7. Utiliser le mécanisme de partage de votre projet pour travailler à deux, après vérification des accès souhaités. Aucune invitation ni publication n'a été envoyée automatiquement.

Le [guide officiel OpenAI des fichiers](https://learn.chatgpt.com/docs/artifacts-viewer) décrit l'édition de sources `.tex` avec aperçu PDF dans les surfaces qui la proposent ; il ne suffit pas à certifier une procédure ZIP spécifique à Prism. En cas d'interface différente, conserver la structure ci-dessus et utiliser l'ajout manuel de fichiers.

## Édition du contenu

- Modifier le texte dans `main.tex`. Chaque page principale est séparée par `\newpage` afin de garder les repères de l'oral ; contrôler les éventuels débordements après une modification longue.
- Ajouter une référence vérifiée dans `references.bib`, puis la citer avec sa clé. Ne pas remplacer une donnée locale par une donnée publiée sans changer explicitement son attribution.
- Les schémas ID/OOD et architecture sont en TikZ, directement éditables dans `main.tex`.
- Le graphique est un PDF intégré : LaTeX n'exécute pas Python et n'accède pas aux données brutes. La régénération est facultative ; elle utilise uniquement le petit CSV inclus. Si ses comptes changent, vérifier le nouveau rapport source, puis actualiser aussi le tableau et les dénominateurs du texte.
- Les statuts « prévu » ne doivent être changés qu'après réalisation et preuve. Aucune mAP ou latence locale n'est disponible à la livraison de ce suivi.

## Compilation locale standard, si TeX est déjà installé

Depuis ce dossier dans PowerShell :

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item main.pdf rapport_suivi_01.pdf
```

Ces commandes sont fournies pour un environnement équipé. **Elles n'ont pas été exécutées sur cette machine**, où `pdflatex` n'était pas disponible. La commande réellement utilisée ici, depuis la racine du dépôt, est :

```powershell
.\tmp\pdfs\tooling\tectonic\tectonic.exe --untrusted --keep-logs --keep-intermediates `
  --outdir tmp/pdfs/build docs/suivi_01_2026-11-11/main.tex
```

Tectonic utilise son cache de ressources et orchestre BibTeX. Il reste un outil local de construction, **absent de l'archive** et non requis dans Prism. Les détails et limites de compilation se trouvent dans `VERIFICATIONS_ET_SOURCES.md`.

## Vérifier le projet Python, sans modifier les sources

Depuis la racine du dépôt, avec l'environnement virtuel existant :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Import-Csv reports/eda/country_summary.csv | Format-Table
git status --short
```

Pour la répétition orale, suivre `PLAN_ORAL_15_MIN.md`. Le rapport principal couvre 9 pages ; l'oral vise **14 min 30**, avec 30 secondes de marge. Le PDF et les preuves sont préparés ; la répétition à voix haute et la validation pédagogique restent à faire par le binôme.
