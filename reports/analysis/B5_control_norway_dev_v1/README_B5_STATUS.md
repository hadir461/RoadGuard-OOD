# RoadGuard-OOD — Etat Deep Learning au 25/11/2026

## Groupe
Nour Ben Hassine et Hadir Felli

## Objectif
Detection des defauts routiers par YOLO11s et evaluation
de la generalisation hors distribution (OOD).

## Protocole
- Domaines ID : India et Japan
- Source complementaire B5 : USA
- Domaine OOD de developpement : Norway
- Domaine OOD de test : Czech
- Classes : D00, D10, D20, D40

## B5-Control — Termine
- Initialisation : checkpoint B4_best.pt
- Architecture : YOLO11s
- Entrainement : India + Japan + USA
- Epoques : 50
- Resolution d'entrainement : 640
- Optimiseur : AdamW
- Seed : 42
- Meilleur modele : best.pt
- Archive : B5_Control_FINAL_50_epochs.zip
- Stockage archive : PC / Kaggle, pas Git classique

## Evaluation Norway DEV

| Modele | mAP50-95 640 | mAP50-95 960 |
|---|---:|---:|
| B4 | 3.785 % | 4.177 % |
| B5-Control | 4.224 % | 4.986 % |

Le passage de 640 a 960 pixels ameliore le score
de B5-Control sur Norway, avec un cout d'inference superieur.

## Analyse des erreurs Norway

Seuil de confiance : 0.25
Seuil d'appariement : IoU >= 0.50

| Indicateur | B4 | B5-Control |
|---|---:|---:|
| TP | 225 | 295 |
| FP | 300 | 368 |
| FN | 2082 | 2012 |
| Petits objets detectes | 89 | 123 |
| Images sans GT avec FP | 57 | 81 |

Les 1600 images Norway contiennent 2307 objets annotes,
dont 1816 avec une surface inferieure a 1 % de l'image.

Une galerie visuelle de 24 images a ete generee.
Ces exemples sont diagnostiques et non representatifs.

## B5-DG — Prepare, pas encore entraine

Hypothese experimentale :
ajouter RandomGamma(p=0.35) aux augmentations
Albumentations habituelles pour tester la robustesse
photometrique entre domaines.

Configuration prevue :
- Architecture : YOLO11s
- Initialisation : B4_best.pt
- Donnees : India + Japan + USA
- Epoques : 50
- Resolution : 640
- Seed : 42
- Checkpoints periodiques : toutes les 5 epoques

Le precontrole Ultralytics 8.4.218 / Albumentations
2.0.8 est reussi. Aucun resultat B5-DG n'est encore acquis.

## Travail restant

1. Entrainer B5-DG et sauvegarder ses artefacts.
2. Comparer B5-DG a B4 et B5-Control sur Norway DEV.
3. Evaluer les modeles sur le meme test ID.
4. Evaluer Czech OOD avec un protocole fixe.
5. Finaliser les tableaux, analyses et conclusions.

## Precautions scientifiques

- Norway est un domaine OOD de developpement.
- Czech a deja ete examine historiquement : ce domaine
  n'est plus parfaitement aveugle.
- Les gains OOD restent modestes et ne permettent pas
  encore de conclure que la generalisation est resolue.
- Ne pas confondre les metriques mAP et les comptages
  TP/FP/FN a un seuil fixe.
- Ne pas attribuer exclusivement les gains B5-Control
  a l'ajout USA sans controle du budget d'entrainement.
