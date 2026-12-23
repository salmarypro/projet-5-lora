# Réflexion éthique

Adapter un modèle génératif à un savoir-faire artisanal vivant soulève des questions qui
dépassent la technique. Cette note recense les risques identifiés, les mesures prises dans
le projet et les limites qui demeurent.

## 1. Droits sur les images

**Risque.** Utiliser des photographies sans autorisation, ou sans créditer leurs auteurs.

**Mesures.**
- Uniquement des images sous licence libre (CC0, CC BY, CC BY-SA), vérifiée automatiquement à
  partir des métadonnées de Wikimedia Commons puis relue ; licences NC et ND exclues.
- Auteur, licence et URL de chacune des 38 images dans [licences.csv](licences.csv) ; crédits
  rappelés dans la démo et dans la fiche du modèle.
- Le Maroc ne prévoit pas de liberté de panorama : les vues d'ensemble de bâtiments ont été
  écartées au profit de détails d'ornement.
- Aucune personne identifiable dans le jeu de données.

**Limite.** La majorité des images est sous CC BY-SA. Savoir si cette clause s'étend aux poids
d'un modèle entraîné reste juridiquement ouvert : les poids ne sont pas publiés, et toute
diffusion devrait respecter les conditions décrites dans la [fiche du modèle](fiche_modele.md).

## 2. Patrimoine culturel et artisans

**Risque.** Le zellige est un savoir-faire transmis par des maîtres artisans (*maâlems*), qui
taillent chaque pièce à la main. Un modèle qui en imite l'apparence peut :
- banaliser ce savoir-faire en le réduisant à un « filtre » visuel ;
- faciliter des produits imitant l'artisanat, au détriment économique des artisans ;
- entretenir une image figée ou exotique du Maroc.

**Mesures.**
- Le projet se limite à un usage pédagogique et exploratoire ; les usages commerciaux qui se
  présenteraient comme de l'artisanat authentique sont déclarés hors périmètre.
- Les documents nomment le zellige et son origine, et rappellent qu'il s'agit d'images générées.

**Limite.** Aucun artisan ni spécialiste n'a été consulté pour juger la fidélité du style. C'est
la principale amélioration à apporter à une version future.

## 3. Attribution culturelle

**Risque.** L'origine de certains arts décoratifs du Maghreb fait l'objet de débats publics
sensibles. Un modèle ou ses légendes pourraient attribuer un style de façon erronée.

**Mesures.** Le jeu de données est constitué de photographies de zellige marocain ; les légendes
décrivent ce qui est visible (couleurs, motifs, objets) sans affirmation historique. Le
vocabulaire du projet reste descriptif.

## 4. Calligraphie et contenu religieux

**Risque.** Quatre images contiennent des bandeaux de calligraphie arabe, dont certains peuvent
reproduire des textes religieux. Un modèle de diffusion ne sait pas écrire : il produit des
pseudo-écritures sans sens, ce qui peut heurter si elles imitent un texte sacré.

**Mesures.** La calligraphie n'est jamais visée par les prompts d'évaluation ni par les exemples
de la démo ; la fiche du modèle déconseille de générer de la calligraphie.

**Limite.** Le modèle peut tout de même produire des pseudo-écritures, surtout pour des prompts
de murs décorés. Une version future pourrait retirer ces quatre images ou recadrer les bandeaux.

## 5. Transparence et usages trompeurs

**Risque.** Faire passer une image générée pour une photographie de monument réel.

**Mesures.** La démo affiche que les images sont générées et les compare explicitement au modèle
de base. Le filtre de sécurité de Stable Diffusion est conservé.

## 6. Artistes vivants et données personnelles

Aucun nom d'artiste n'est utilisé dans les légendes ni dans les prompts, conformément au cahier
des charges. Aucune donnée personnelle n'est collectée ; la démo ne conserve pas les prompts.

## 7. Coût environnemental

Le choix de LoRA plutôt que d'un réentraînement complet réduit fortement le calcul : quelques
minutes de GPU par adaptateur, environ 3 heures pour toute la grille d'expériences. La grille
a été conçue pour économiser du calcul (un seul entraînement par rang, évalué à plusieurs
étapes grâce à un taux d'apprentissage constant).

## Synthèse

| Risque | Mesure principale | Reste à faire |
|---|---|---|
| Droits sur les images | licences libres, crédits complets | clarifier le statut des poids avant toute diffusion |
| Patrimoine et artisans | usage pédagogique, hors périmètre commercial | consulter des artisans |
| Attribution culturelle | légendes descriptives | — |
| Calligraphie religieuse | non ciblée, déconseillée | retirer ou recadrer 4 images |
| Usages trompeurs | images signalées comme générées | — |
