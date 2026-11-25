# Revue des candidats de similarité — étape 2.2

Cette note complète les rapports précédents sans les remplacer. Les 984 paires
ont été revérifiées structurellement (chemins, pays, distance dHash <= 4).
La galerie [similarity_review.html](similarity_review.html) présente chacune
pour inspection humaine. Il ne s'agit pas de 984 doublons confirmés.

## Cinq paires India/Japan examinées visuellement

La planche [cross_country_review.jpg](cross_country_review.jpg) a été examinée
par l'assistant. Les observations ci-dessous portent sur les vignettes ; elles
ne remplacent pas une validation humaine sur les originaux.

| India | Japan | dHash | Observation visuelle |
| --- | --- | ---: | --- |
| India_008901 | Japan_000464 | 3 | Grande route ouverte contre virage boisé avec glissière ; scènes apparemment distinctes. |
| India_000934 | Japan_003538 | 4 | Route avec véhicule contre voie étroite avec regard et végétation ; scènes apparemment distinctes. |
| India_001511 | Japan_002953 | 4 | Route ouverte contre rue bordée d'immeubles et câbles ; scènes apparemment distinctes. |
| India_004731 | Japan_008609 | 4 | Route ouverte boisée contre rue urbaine avec voiture claire ; scènes apparemment distinctes. |
| India_009736 | Japan_008609 | 3 | Même contraste route ouverte/rue urbaine ; scènes apparemment distinctes. |

Les compositions route/ciel/végétation peuvent produire des collisions dHash.
Ces observations ne changent aucun lien : la politique conservatrice conserve
les composantes indivisibles. Aucune image n'est supprimée pour similarité.

## Groupes à inspecter en priorité

| Composante India/Japan | Images avant filtrage | Images retenues | Affectation |
| --- | ---: | ---: | --- |
| g_aca1949574b7f246 | 5 | 4 | train_id |
| g_b402e3cf5f911b10 | 2 | 2 | val_id |
| g_e8a7f60722f2a46a | 141 | 134 | train_id |

Le graphe complet comporte 275 composantes non triviales, dont une de 141
images et une de 55. La transitivité peut réunir des images visuellement
différentes : il faut examiner ces grands groupes, sans interpréter leur taille
comme une preuve de séquence commune. Les images exclues restent des ponts
dans le graphe avant affectation des images retenues.

Aucun lien candidat ID/Czech ni doublon SHA-256 n'a été détecté. Les groupes
retenus ne traversent pas les splits. Cela ne garantit pas l'indépendance des
trajets : aucun identifiant de trajet ou de séquence n'est validé. Les autres
paires restent à valider visuellement par l'équipe. Czech demeure exclusivement
test_ood ; cette revue ne sert à aucune sélection de modèle.
