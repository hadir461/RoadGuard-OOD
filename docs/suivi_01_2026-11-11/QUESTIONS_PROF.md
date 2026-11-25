# Quinze questions techniques probables

Réponses fondées sur le code inspecté et le rapport. Les expériences B0–B3 sont prévues ; aucun score de détection n'est disponible.

1. **Pourquoi RDD2022 ?** Les annotations de détection et les identifiants de pays permettent de définir des domaines sources et un domaine tenu à l'écart. Le choix répond à notre question de transfert, pas seulement à un critère de taille. La licence et la qualité doivent encore être clarifiées pour les usages futurs.

2. **Pourquoi pas RDD2020 ?** Il est pertinent et déjà multinational. RDD2022 élargit les pays et conditions d'acquisition, et ses archives sont disponibles localement. Nous n'avons pas réalisé de benchmark entre éditions. Leur recouvrement interdit de les supposer indépendantes.

3. **Pourquoi YOLO11n ?** C'est une variante légère de détection, compatible avec adaptation de poids pré-entraînés et export ONNX. Le choix vise un budget limité ; il ne prouve pas qu'elle soit optimale ni qu'elle fonctionnera en temps réel sur notre machine. Un essai court doit mesurer la mémoire et le temps.

4. **Pourquoi pas un CNN de classification ?** Une image peut contenir plusieurs dégradations. Un classifieur global ne donne pas leurs positions. Un détecteur fournit une classe et une boîte pour chaque objet ; YOLO repose lui aussi sur un réseau de vision, mais sa sortie et sa tâche sont différentes.

5. **Pourquoi auditer avant les splits ?** Pour identifier données manquantes, boîtes incohérentes, classes inattendues et groupes proches avant de les répartir. Si l'on découvre ensuite qu'un quasi-doublon traverse deux partitions, les métriques peuvent être contaminées et les comparaisons devoir être refaites.

6. **Pourquoi des pays distincts ?** Ils donnent une séparation de domaines simple et vérifiable. Le candidat Czech restera totalement hors entraînement. Le choix est à confirmer avant les entraînements ; un seul pays cible ne permet pas une conclusion universelle.

7. **Qu'est-ce que le domain shift ici ?** Une différence entre les distributions source et cible : capture, résolution, apparence des routes, fréquence et taille des classes. Les pays agrègent ces facteurs. OOD ne veut pas dire nouvelles classes à reconnaître, et l'effet observé ne pourra pas être attribué causalement au seul pays.

8. **Comment prévenir les fuites ?** Rechercher doublons exacts et quasi-doublons, grouper les séquences quand elles sont identifiables, figer les manifestes et n'augmenter que le train. Choisir les modèles et seuils sur validation ID. Le contrôle de contenu et les manifestes n'existent pas encore ; nous ne prétendons pas les avoir validés.

9. **Pourquoi mAP50–95 ?** Elle évalue la précision moyenne à plusieurs exigences de recouvrement, de 0,50 à 0,95 par pas de 0,05. Elle pénalise les localisations approximatives qu'une seule IoU à 0,50 pourrait tolérer. Nous fournirons aussi AP par classe, rappel et effectifs ; aucune mAP n'est calculée par l'audit.

10. **Comment convertir XML vers YOLO ?** Après décision explicite sur les coordonnées : associer D00/D10/D20/D40 à 0/1/2/3 et écrire centre et dimensions normalisés. Pour des bords géométriques : `xc=(xmin+xmax)/(2W)`, `yc=(ymin+ymax)/(2H)`, `w=(xmax-xmin)/W`, `h=(ymax-ymin)/H`. Une origine VOC inclusive requiert une transformation cohérente préalable ; ne pas mélanger les conventions ni clamp silencieusement les anomalies. La conversion reste à implémenter et à tester par superposition visuelle. Les labels hors cible exigent une politique documentée, sans inventer leur remappage.

11. **Quels risques présentent les déséquilibres ?** Les gradients et métriques agrégées peuvent privilégier des sources ou classes fréquentes. Nous observons seulement 68 instances D10 en Inde. B2 testera d'abord un échantillonnage équilibré par pays à budget constant ; une pondération par classe serait une ablation distincte. Un jeu multi-objet empêche de déduire directement une stratégie d'images des seuls comptes d'instances.

12. **Quel avancement est effectivement terminé ?** Audit récursif, associations par nom, contrôles XML/classes/boîtes, statistiques et six rapports locaux ; 27 tests réexécutés avec succès. Les rapports consignent 21 041 décodages réussis. Aucun entraînement, split, conversion YOLO, DVC, MLflow ou service applicatif n'est démontré dans l'état inspecté.

13. **Quel est l'apport scientifique ?** Un protocole documenté de généralisation par pays, une préparation de données vérifiable et des ablations comparables. La contribution n'est pas une architecture nouvelle ; l'intérêt expérimental devra être établi par les futurs résultats et leur analyse critique.

14. **Quelle est la prochaine expérience ?** Avant B0 : décider de la politique des labels hors cible, inspecter des annotations/vides, rechercher les doublons puis figer les partitions et convertir. Le premier entraînement sera B0 avec un budget mesuré et une validation ID, sans consultation des scores OOD.

15. **Comment garantir la reproductibilité ?** Lier commit, versions de données, manifestes, configuration, poids initiaux, graines, environnement et métriques. Git est en place ; DVC/MLflow sont prévus. Les rapports actuels n'intègrent pas encore leur date d'exécution ou version de moteur. Fixer une graine ne garantit pas à lui seul le déterminisme de toutes les opérations GPU.

## Trois questions à poser à Haythem Ghazouani

- Le candidat Czech et les effectifs par classe sont-ils suffisants pour l'évaluation OOD visée ?
- Un pilote de 2 000 à 4 000 images sources serait-il adapté pour mesurer le budget avant extension ?
- Pour le premier benchmark, faut-il prioriser l'ablation photométrique B1 ou l'équilibrage des sources B2 ?
