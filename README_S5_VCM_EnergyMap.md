# README — S5 : VCM-EnergyMap
## Caractérisation énergétique d'une chaîne VCM Base Layer

**État du projet au 1er décembre 2026 :** première campagne expérimentale terminée ; analyse comparative et validation métrologique en cours.

---

## 1. Objectif scientifique

Le projet VCM-EnergyMap étudie l'influence du point de fonctionnement d'une chaîne de compression vidéo sur :

- le débit et le nombre de bits par pixel (BPP) ;
- la qualité des images reconstruites ;
- le temps d'encodage et de décodage ;
- l'énergie consommée par le CPU ;
- le coût temporel et énergétique de la détection d'objets.

**Question de recherche**

> Comment le point de fonctionnement d'une chaîne VCM influence-t-il la précision de la tâche, le débit, le temps et l'énergie, et quels composants expliquent les variations observées ?

L'objectif est de produire une cartographie expérimentale et reproductible du coût énergétique de la chaîne VCM, avant toute recherche d'optimisation.

## 2. Périmètre expérimental

La campagne actuelle porte sur le **Base Layer de VCM**. La chaîne étudiée comprend :

1. les images sources ;
2. l'encodage VCM ;
3. la génération et l'écriture du bitstream ;
4. le décodage VCM ;
5. les images reconstruites ;
6. la détection d'objets avec YOLOv5s.

Aucun entraînement ou réentraînement du détecteur n'est effectué dans cette campagne. Les résultats d'encodage, de décodage et de détection sont conservés comme étapes distinctes.

## 3. Plateforme matérielle et logicielle

### Matériel

- Système : Windows 11.
- Processeur : Intel Core i5-6300U.
- Cœurs : 2 cœurs / 4 threads.
- Mémoire RAM : environ 7,88 Go.
- GPU : Intel HD Graphics 520.
- Détection : exécution CPU.

### Environnement logiciel

- Python : 3.10.11.
- PyTorch : 2.4.1+cpu.
- Torchvision : 0.19.1.
- NumPy : 1.24.4.
- CodeCarbon : 3.3.2.
- Matplotlib : 3.10.9.

Les versions et paramètres exacts doivent être conservés avec les scripts et les fichiers de configuration utilisés pour chaque campagne.

## 4. Périmètre énergétique et méthode de mesure

La mesure énergétique actuellement utilisée repose sur le compteur matériel RAPL accessible par Windows EMI.

- Source : `WindowsEmiBackend`.
- Type : `hardware_counter`.
- Domaine : `RAPL_Package0_PKG`.
- Grandeur : énergie CPU Package, exprimée en joules (J).

Cette mesure concerne le domaine CPU Package. Elle ne représente pas directement la consommation électrique totale de l'ordinateur (écran, alimentation, périphériques et autres domaines non inclus).

### Statut de caractérisation

Dans les résultats V6.1, les champs suivants sont présents :

- `n_energy_reportable = 0` ;
- `energy_resolution_status = pending_characterisation` ;
- `energy_reportable = False`.

Cela signifie que le protocole logiciel n'a pas encore validé un modèle d'incertitude suffisant pour qualifier les mesures comme pleinement reportables. Cela ne signifie pas que les lectures RAPL sont absentes ou que toute la campagne est invalide.

Les valeurs énergétiques brutes peuvent être étudiées à titre exploratoire et comparatif, à condition de conserver cette réserve. Il ne faut pas leur attribuer une précision métrologique qui n'a pas été démontrée.

La caractérisation complémentaire devra notamment examiner la granularité du compteur, sa période de mise à jour, sa stabilité, la répétabilité des mesures et les perturbations dues aux processus en arrière-plan. La variabilité entre répétitions ne suffit pas, à elle seule, à caractériser l'incertitude de l'instrument.

Aucune soustraction d'énergie idle n'est appliquée aux résultats principaux. Les valeurs principales sont les énergies CPU Package brutes. Une éventuelle énergie nette ne pourra être calculée qu'avec une baseline idle fiable, mesurée selon un protocole documenté.

## 5. Données de la première campagne

Séquence actuellement étudiée :

- Répertoire des images : `videos_5/input_png`.
- Nombre d'images disponibles : 145.
- Résolution source : 768 × 432 pixels.
- Résolution secondaire testée : 384 × 216 pixels.
- Images traitées par répétition : 8.

La campagne actuelle porte sur une seule séquence. Le cahier des charges prévoit au moins quatre séquences annotées présentant des contenus contrastés. L'intégration des trois autres séquences reste à réaliser.

Les annotations doivent être associées aux images correspondantes pour calculer correctement les métriques de détection.

## 6. Modèle de détection et paramètres figés

Le détecteur utilisé est YOLOv5s.

Paramètres de la campagne :

- Poids : `yolov5s.pt`.
- Taille d'entrée : 640.
- Seuil de confiance : 0,25.
- Seuil IoU : 0,45.
- Classes étudiées : person (0) et car (2).
- Exécution : CPU.

Le même détecteur et les mêmes paramètres sont utilisés pour les images originales et reconstruites.

**Important :** le nombre de boîtes détectées n'est pas une mesure de précision. La précision, le rappel, mAP@0.5 et mAP@0.5:0.95 nécessitent une comparaison avec les annotations de référence.

## 7. Configurations expérimentales

La première campagne comprend 12 configurations. Trois checkpoints, deux valeurs de GOP et deux résolutions sont étudiés.

| Configuration | GOP | Résolution | Checkpoint |
|---|---:|---:|---|
| C1 | 4 | 768 × 432 | base_1 |
| C2 | 4 | 768 × 432 | base_3 |
| C3 | 4 | 768 × 432 | base_4 |
| C4 | 4 | 384 × 216 | base_1 |
| C5 | 4 | 384 × 216 | base_3 |
| C6 | 4 | 384 × 216 | base_4 |
| C7 | 8 | 768 × 432 | base_1 |
| C8 | 8 | 768 × 432 | base_3 |
| C9 | 8 | 768 × 432 | base_4 |
| C10 | 8 | 384 × 216 | base_1 |
| C11 | 8 | 384 × 216 | base_3 |
| C12 | 8 | 384 × 216 | base_4 |

Chaque configuration comporte 8 répétitions.

### Bilan de la campagne

- 12 configurations terminées.
- 8 répétitions par configuration.
- 96 répétitions codec au total.
- 8 images par répétition, soit 768 mesures d'images codec.
- Pour YOLO : 8 répétitions sur les images originales et 8 sur les images reconstruites par configuration.
- Les 12 configurations ont terminé avec un code de retour 0.

Les répétitions brutes sont conservées. Aucune répétition ne doit être supprimée uniquement parce qu'elle est atypique. Toute analyse de sensibilité éventuelle doit être séparée des résultats principaux et justifiée.

## 8. Mesures collectées

### Codec

Les résultats disponibles comprennent notamment :

- débit ;
- BPP ;
- PSNR ;
- temps d'encodage ;
- temps de décodage ;
- énergie CPU Package brute d'encodage ;
- énergie CPU Package brute de décodage ;
- type de frame I/P ;
- temps par composant ;
- fenêtres énergétiques associées au profilage.

Le débit dépend de la fréquence d'images. Lorsque le paramètre FPS n'est pas fourni, le protocole actuel utilise une hypothèse de 30 FPS (`fps_assumed = True`). Cette hypothèse doit être vérifiée par rapport aux métadonnées de la séquence et documentée dans les résultats concernés. Le BPP n'est pas dépendant de cette hypothèse de FPS.

### YOLO

Les fichiers de mesures contiennent notamment :

- temps de traitement ;
- énergie CPU Package brute ;
- puissance moyenne calculée ;
- nombre de détections ;
- distinction entre images originales et reconstruites.

Les mesures YOLO sont réalisées sur des lots de 8 images. Elles doivent être analysées séparément des mesures du codec. Les valeurs par image peuvent être calculées en divisant les mesures de lot par 8, en indiquant explicitement qu'il s'agit d'une moyenne par image.

## 9. Décomposition par composant

Le profilage distingue des composantes temporelles de la chaîne et des fenêtres énergétiques associées.

Les résultats temporels et énergétiques doivent être présentés séparément. Une répartition de l'énergie CPU Package selon des fenêtres temporelles ne constitue pas automatiquement une mesure indépendante de l'énergie physique de chaque composant.

Les composants non instrumentés et les valeurs estimées doivent être identifiés explicitement comme tels. Il ne faut pas attribuer artificiellement une énergie à un composant lorsque seule une estimation ou un proxy est disponible.

## 10. Organisation des résultats

Répertoire de la campagne :

`results/VCM_EnergyMap/exp3_v52_8f_r8_base134/`

Éléments de référence actuellement identifiés :

- `_master_codec_yolo_FIXED_20261201_142933/master_codec_yolo_96_repetitions_FIXED.csv` : tableau maître corrigé, avec 96 répétitions codec et les mesures YOLO associées.
- `_consolidated_yolo_20261201_133711/yolo_all_configurations_raw.csv` : mesures YOLO brutes consolidées.
- `_consolidated_yolo_20261201_133711/yolo_summary_12_configs.csv` : résumé YOLO par configuration.
- `generate_final_comparative_figures.py` : script de génération des figures comparatives.
- `_FINAL_COMPARATIVE_FIGURES/statistics_12_configurations.csv` : statistiques descriptives des 12 configurations.
- `_batch_20261201_042027/batch_summary.json` : résumé de l'exécution de la campagne.

Les fichiers bruts propres à chaque configuration doivent être conservés. Le tableau maître corrigé doit être utilisé à la place de l'ancien tableau maître affecté par un problème de conversion des décimales dans PowerShell.

Les chemins ci-dessus sont ceux identifiés pendant la campagne et doivent être vérifiés sur la machine avant une reproduction.

## 11. Figures comparatives déjà générées

Huit figures PNG et leurs versions PDF ont été générées :

1. `fig01_codec_energy_comparison` : énergie codec.
2. `fig02_codec_time_comparison` : temps codec.
3. `fig03_bitrate_vs_psnr` : débit en fonction du PSNR.
4. `fig04_yolo_energy_comparison` : énergie YOLO, original et reconstruit.
5. `fig05_yolo_time_comparison` : temps YOLO.
6. `fig06_yolo_repeatability_boxplots` : variabilité des répétitions YOLO.
7. `fig07_energy_vs_bitrate` : énergie codec en fonction du débit.
8. `fig08_metric_correlations` : corrélations exploratoires entre métriques.

Les statistiques sont enregistrées dans `statistics_12_configurations.csv`.

Les corrélations calculées sur les moyennes des 12 configurations sont exploratoires. Elles ne démontrent pas de causalité et doivent être interprétées avec prudence compte tenu du nombre de configurations.

## 12. Limites et précautions d'interprétation

1. L'incertitude et la résolution du compteur RAPL ne sont pas encore caractérisées.
2. Les mesures CPU Package ne représentent pas l'énergie totale de la machine.
3. Le statut `pending_characterisation` doit être conservé jusqu'à validation métrologique.
4. Les nombres de détections ne remplacent pas les métriques calculées à partir des annotations.
5. Les répétitions atypiques, notamment C8, restent présentes dans les résultats principaux.
6. L'hypothèse de 30 FPS doit être vérifiée et documentée.
7. Les estimations énergétiques par composant doivent être distinguées des mesures matérielles directes.
8. Les processus en arrière-plan peuvent perturber les mesures ; leur présence doit être surveillée et consignée.

## 13. Travaux restant à réaliser

### Analyse de la première séquence

1. Terminer les statistiques descriptives des 12 configurations.
2. Calculer les énergies moyennes par image pour l'encodage et le décodage.
3. Comparer encodeur et décodeur.
4. Étudier l'effet de la résolution, du GOP et du checkpoint.
5. Analyser le compromis débit–PSNR–temps–énergie.
6. Analyser séparément le temps et l'énergie YOLO sur les images originales et reconstruites.
7. Examiner la variabilité et les répétitions atypiques.
8. Finaliser la décomposition temporelle et énergétique par composant, en distinguant mesure et estimation.

### Validation énergétique

1. Examiner les métadonnées et les informations RAPL déjà enregistrées.
2. Concevoir un test complémentaire ciblé de caractérisation du compteur.
3. Étudier sa granularité, sa période de mise à jour, sa stabilité et les sources d'incertitude.
4. Documenter les limites et le statut de reportabilité.

Cette étape ne nécessite pas de relancer les 12 configurations.

### Extension aux quatre séquences

1. Sélectionner au moins quatre séquences annotées et contrastées.
2. Conserver le même modèle, les mêmes poids et le même protocole d'évaluation.
3. Réutiliser les mêmes points de fonctionnement et le même nombre de répétitions, sauf justification documentée.
4. Produire une cartographie précision–débit–temps–énergie sur l'ensemble des séquences.

### Synthèse scientifique

1. Identifier les configurations atteignant une précision cible.
2. Comparer les configurations préférables selon le débit et selon l'énergie.
3. Expliquer les principaux postes de coût.
4. Rapporter les résultats négatifs et les menaces à la validité.
5. Formuler des recommandations reproductibles.

## 14. Principes de reproductibilité

- Ne pas modifier ni supprimer les résultats bruts.
- Réutiliser les fichiers existants pour les analyses qui ne nécessitent pas de nouvelles mesures.
- Conserver les scripts, configurations, versions logicielles et poids du modèle.
- Documenter les paramètres, les unités, les hypothèses et les éventuels écarts au protocole.
- Séparer les mesures matérielles, les calculs dérivés et les estimations/proxies.
- Conserver toutes les répétitions et justifier toute analyse de sensibilité.
- Utiliser un protocole identique pour les différentes séquences afin de rendre les comparaisons valides.

---

**État synthétique :** la première campagne de 12 configurations et 8 répétitions est terminée. Les résultats comparatifs initiaux sont générés. L'analyse détaillée, la caractérisation métrologique de RAPL, l'évaluation de détection fondée sur les annotations et l'extension à quatre séquences restent à réaliser.
