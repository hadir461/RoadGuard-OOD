# RoadGuard-OOD : décision sur le modèle final

**Décision formalisée le 18 novembre 2026 — Phase 2.7C.**

## Modèle retenu et périmètre autorisé

**B2 YOLO11n à 640 pixels est retenu comme modèle de démonstration. Sa robustesse OOD n'est pas validée.** L'intégration est possible dans un prototype expérimental avec limites documentées et examen humain. **Le déploiement réel autonome n'est pas autorisé. Aucun nouvel entraînement B3 n'est engagé.**

| Élément | Décision |
| --- | --- |
| Modèle | B2, entraînement ID complet, 12 673 images India/Japan |
| Checkpoint source | `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt` |
| Copie de transfert identique | `artifacts/roadguard_B2_visual_review/B2_best.pt` |
| SHA-256 figé | `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` |
| Classes | D00=0, D10=1, D20=2, D40=3 |
| Résolution de référence | 640 pixels |
| Critère de choix | Validation ID uniquement ; aucun choix de modèle ou de seuil sur Czech |
| Usage | Démonstration et prototype expérimental, sans promesse de détection exhaustive |
| Usage réel autonome | Non autorisé par cette décision |
| Suite immédiate | Validation humaine de la synthèse ; aucune exécution E4/MLOps automatique |

## Justification scientifique

Les maxima de validation ID sauvegardés sont 0,17778 pour B0, 0,18303 pour B1 et 0,21214 pour B2 en mAP50-95. Ces journaux soutiennent le choix de B2. Ils ne reconstituent pas intégralement la fitness interne qui a produit `best.pt`.

Le test ID archivé confirme une progression : mAP50-95 B2 = **0,222287166346195**, contre 0,1883217367758196 pour B0 et 0,19313646225486397 pour B1. Les gains sont respectivement 3,3965 et 2,9151 points. Le test ID confirme le résultat après sélection ; il n'est pas le critère de choix.

Sur Czech, mAP50-95 B2 = **0,05251620377498791**, soit une baisse relative de **76,37 %** par rapport à ID. D20 passe de 0,34330223 à 0,05256302 et D40 de 0,18489658 à 0,01259448. Les performances ne valident donc pas une robustesse OOD. B2 ne dépasse d'ailleurs pas B0 pour toutes les classes Czech.

L'analyse à seuil fixé des 32 images confirme **17 TP, 10 FP et 41 FN**, dont 3 TP et 22 FN sur les 25 GT Czech sélectionnées. Ce sont des résultats locaux à un échantillon stratifié, pas une estimation des performances du dataset complet. Les exemples montrent des défauts manqués, des scores faibles et des problèmes de localisation ; ils ne prouvent pas une cause unique.

Les résultats Czech de B0/B1 étaient connus avant B2. Czech reste un **benchmark diagnostique post hoc**, même si ses fichiers n'ont pas servi à l'entraînement. Il ne peut pas être présenté comme un test externe aveugle ou servir à optimiser B3.

## Limites à rendre visibles dans le prototype

- L'absence de boîte prédite ne signifie pas que la route est dépourvue de dégradation.
- Les sorties dépendent des quatre classes et des annotations disponibles ; les objets hors cible des images mixed ne sont pas annotés dans les labels YOLO du protocole.
- Les défauts D20 et D40 présentent des difficultés majeures en Czech. Les effets de l'échelle, de l'apparence, des annotations et de la confiance ne sont pas isolés causalement.
- Les scores de confiance ne sont pas une probabilité de sûreté calibrée. Le seuil diagnostique 0,25 n'est pas un seuil de déploiement validé et ne doit pas être optimisé sur Czech.
- Les 32 images ne constituent pas une certification de robustesse ; une analyse humaine reste nécessaire.

## Conditions avant une future intégration MLOps

L'intégrité locale du checkpoint, du manifeste et des résultats visuels est vérifiée. **Aucun blocage d'intégrité n'a été identifié pour préparer ultérieurement un prototype expérimental.** Cela ne valide pas encore son exécution en service.

Avant toute intégration autorisée séparément, il restera à conserver le checkpoint et ses empreintes, à tracer les versions et prétraitements, puis à vérifier la parité numérique et fonctionnelle si un export ONNX est réalisé. Les fichiers de données, poids et secrets restent hors Git. Ces contrôles futurs ne sont ni exécutés ni présumés réussis dans 2.7C.

Les blocages scientifiques pour un usage réel autonome demeurent : déficit OOD, absence de benchmark externe non consulté, incertitude sur l'exhaustivité des annotations et absence de validation opérationnelle/calibration. Les lacunes historiques B0/B1 et l'absence de prédictions exhaustives des six tests restent documentées. Elles ne sont pas réparées par les 32 exports B2.

## E4 et calendrier

E4 reste une ablation facultative du même B2 à **640 contre 896 pixels sur la validation ID complète**, en maintenant le reste du protocole identique. Czech est exclu de la sélection. Aucun pipeline E4, aucune inférence et aucun entraînement ne sont créés à cette étape.

Les inputs et le checkpoint existent, mais le temps GPU et la marge avant échéance ne sont pas démontrés par les archives. La faisabilité sans retard MLOps n'est donc pas certifiée. **E4 ne bloque pas la démonstration B2 à 640** ; elle doit être différée si elle menace le calendrier. YOLO11s et SAHI ne sont pas des améliorations OOD garanties en l'absence d'évaluation contrôlée, et aucun B3 n'est lancé.

## Preuves de la décision

Voir [diagnostic_final_2_7C.md](diagnostic_final_2_7C.md) pour les six évaluations, les tableaux par classe et pays, les empreintes, les limites et les commandes de vérification. Les résultats visuels proviennent exclusivement de `artifacts/roadguard_B2_visual_review/roadguard_B2_diagnostic_2_7B2.zip`, contrôlé sans modification. La présente décision reste dans le périmètre universitaire expérimental et attend la validation humaine avant toute étape suivante.
