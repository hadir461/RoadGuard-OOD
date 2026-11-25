# Premier suivi : 15 minutes maximum

Nour Ben Hassine et Hadir Felli — 11 novembre 2026 — Haythem Ghazouani.

Les pages indiquées sont les pages numérotées du rapport, hors couverture. Le PDF est un support de discussion, pas un diaporama à lire. Le guide impose une démonstration technique sans slides ; son organisation de soutenance finale ne doit pas être confondue avec ce premier suivi. Répéter l'oral à voix haute et couper à 14 min 30 pour garder une marge.

| Temps | Intervenante | Pages / support | Idée essentielle et formulation possible |
|---|---|---|---|
| 0:00–1:40 | Nour | p. 1 | **Question.** « Le sujet est validé ; nous suivons votre recommandation d'auditer avant les partitions et de consolider B0 avant les variantes. OOD signifie ici domaine nouveau, avec les mêmes quatre classes. » |
| 1:40–4:20 | Nour | p. 2 | **Recherche.** RDD2020 établit un précédent multinational ; RDD2022 élargit la diversité. RDD-YOLO propose des modifications de YOLOv8x et des ablations ; notre apport envisagé porte surtout sur le protocole inter-pays. Ne pas annoncer leurs scores comme les nôtres. |
| 4:20–6:10 | Nour | p. 3 | **Dataset.** Comparaison documentaire RDD2020/RDD2022. Expliquer l'intérêt des domaines, les annotations et la licence à clarifier. « Les 47 420 images sont un chiffre publié ; nos fichiers locaux sont comptés séparément. » |
| 6:10–7:30 | Nour | p. 4 | **ID/OOD.** Montrer le schéma : sources Japon/Inde, cible tchèque candidate. Les doublons doivent être recherchés avant split ; le modèle sera sélectionné sur validation ID, jamais sur OOD. |
| 7:30–8:50 | Hadir | p. 5 | **Modèle.** « La variante nano est un point de départ léger, pas une garantie de performance. Nous adapterons des poids pré-entraînés. B1 et B2 testeront des changements contrôlés. » Tout est prévu, aucun entraînement commencé. |
| 8:50–10:00 | Hadir | p. 6–7 | **Résultats d'audit.** 21 041 paires, 25 046 instances cibles, 9 656 autres étiquettes, une boîte de largeur nulle. Montrer la distribution réelle ; souligner les 68 D10 en Inde et la différence de proportion de XML sans objet. |
| 10:00–12:00 | Hadir | VS Code + terminal | **Démo réelle de deux minutes.** Exécuter les tests, ouvrir les tableaux déjà produits et montrer les conditions de coordonnées. Ne pas relancer le décodage complet. Nour intervient pour interpréter une différence entre domaines. |
| 12:00–13:30 | Hadir puis Nour | p. 8–9 | **Limites / plan.** Hadir distingue Git existant et chaîne MLOps prévue. Nour rappelle l'ordre : décision de labels, doublons, splits, B0, ablations, tests indépendants. |
| 13:30–14:30 | Ensemble | p. 9 | **Conclusion et validation.** « Nous disposons d'un audit vérifié. La robustesse du détecteur reste à mesurer. » Poser une ou deux questions prioritaires au professeur. |
| 14:30–15:00 | Ensemble | Marge | Réponse courte ou imprévu technique ; ne pas commencer une nouvelle démonstration. |

## Transitions naturelles

- Nour → Hadir, à 7:30 : « Le protocole est défini au niveau des domaines. Hadir va expliquer le détecteur envisagé et la partie déjà implémentée pour préparer les données. »
- Hadir → Nour, pendant la démo : « Les comptes sont vérifiables dans ce CSV. Nour, qu'est-ce que la rareté de D10 en Inde implique pour notre comparaison ? »
- Nour → conclusion : « Ces écarts sont des propriétés des données, pas des scores de modèle. Nous devons les contrôler avant de conclure sur la généralisation. »

## Démonstration : préparation et commandes

Depuis la racine du dépôt, utiliser l'environnement déjà présent :

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Import-Csv reports/eda/country_summary.csv | Format-Table
Import-Csv reports/eda/class_counts.csv |
    Where-Object { $_.country -eq 'India' -and $_.known_class -eq 'True' } |
    Format-Table
```

Ouvrir avant l'oral `src/data/audit.py` sur `box_error`, le CSV des classes et le PDF. Montrer le mode `rdd2022` qui autorise zéro et le mode historique `voc`. Le test de décodage utilise une image synthétique, pas une prédiction de YOLO.

Ne pas relancer l'audit complet pendant l'oral : son décodage de 21 041 images consommerait le créneau. L'audit complet reste vérifiable hors présentation :

```powershell
.\.venv\Scripts\python.exe -m src.data.audit --input data/raw/RDD2022 --output reports/eda
```

Si le terminal du professeur ne permet pas les dossiers temporaires, afficher la trace réelle dans `preuves/tests_unittest.txt` et expliquer cette limite d'environnement. Ne pas présenter ce secours comme une nouvelle exécution réussie.

## Réponses à éviter

- « Le modèle est robuste » : aucun modèle n'a encore été évalué.
- « Nous n'avons aucun doublon » : seuls les doublons de noms ont été contrôlés ; aucun contrôle de contenu n'existe encore.
- « Les XML vides sont tous de vrais négatifs » : leur annotation doit être revue.
- « Toutes les classes inconnues sont des erreurs » : elles sont d'abord hors taxonomie cible.
- « DVC/MLflow sont terminés » : ils ne sont pas configurés dans l'état inspecté.

La répartition concerne cet oral. Elle ne remplace pas les responsabilités techniques proposées dans le cadrage ; les deux étudiantes doivent maîtriser le protocole, le code et les limites.
