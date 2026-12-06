# V6_HANDOFF.md — continuité de la session VCM-EnergyMap V6 (noyau)

Document de reprise : une nouvelle conversation doit pouvoir continuer avec ce fichier + les fichiers du dossier `v6/`.
Rédigé à l'issue de la construction du noyau V6. Les faits « vérifiés » ont été exécutés ; les autres sont explicitement marqués.

## 1. Contexte scientifique (résumé)
Projet de Master **VCM-EnergyMap** : comment le point de fonctionnement du codec **VCM Base Layer** influence débit/BPP, qualité
(PSNR, MS-SSIM), précision de détection (YOLOv5s : precision, recall, mAP50, mAP50-95), temps et énergie.
Contraintes : Base Layer seulement, aucun réentraînement (codec ni YOLO), même détecteur et mêmes paramètres pour originales et
reconstruites, séparer prétraitement / encodage / décodage / inférence, ne jamais présenter une estimation comme une mesure.
Machine : Windows (build 22621), Intel Core i5-6300U (2 cœurs / 4 threads), CPU seulement, Python 3.10, PyTorch CPU, CodeCarbon 3.3.2,
backend EMI détecté, canal `RAPL_Package0_PKG`. RAM = modèle CodeCarbon (constant). Environnement `svc_env_hp`.

## 2. Décisions validées par l'utilisateur
1. Énergie des composants **uniquement** pour segments/blocs dont la résolution est fiable ; jamais d'énergie répartie par proportion
   de temps ; temps séparés conservés pour les opérations entrelacées.
2. Pas de composant « calcul du résidu » (n'existe pas) ; correspondance avec `R_analysis`, à expliquer dans le README.
3. Images originales de référence YOLO **à chaque résolution** ; entrée du détecteur fixe 640×640.
4. FPS = `null` tant que non vérifié ; BPP et taille du bitstream calculés ; **pas de bit/s inventés**.
5. Montée en charge : pilote (1 configuration × 3 répétitions) → une résolution complète → campagne complète (10 répétitions) ;
   aucune exécution réelle sans autorisation explicite.
6. Livraison par étapes : noyau d'abord, validation sur le PC, ensuite les autres modules.
7. Lecture directe EMI comme mesure principale **après validation matérielle**, CodeCarbon en recoupement ; CPU PKG = métrique principale ;
   `--run` reste possible sans validation avec marquage « non validé énergétiquement ».

## 3. Fichiers du projet (anciens, NON modifiés) — archive `vcm_energymap_bitstream_patch.zip`
`base_codec.py` (BaseLayerCodec), `entropy_codec.py` (constriction), `bitstream.py`, `profiling.py` (Profiler), `test_base_profiled.py`
(CLI : encode/decode/evaluate/roundtrip/energy), `energy_profiling.py` (EnergyMeter, CodeCarbon, ancien), `run_vcm_energymap.py`
(orchestrateur E1), `experiment2_gop_comparison.py` (E2), `test_bitstream.py`, `entropy_models.py` (modifié par l'utilisateur :
`import ac_compat as ac`), `ac_compat.py` (shim torchac/constriction, **non exécuté par le pipeline principal**, importé seulement),
`compare_detection_145.py` (YOLOv5s, 640×640, conf 0,25, NMS 0,45, classes person+car, IoU 0,5:0,95).
Dépôt externe requis, non fourni : `networks_canf`, `Utils`, `loss`, `functional`, `context_model`, `Models`, `models/` et `utils/` de YOLOv5.
Versions antérieures de ma production : V3, V4, V4.1, V5, V5.1, brouillon V5.2 (non approuvé, ne pas intégrer tel quel).

## 4. Fichiers créés dans cette étape (dossier `v6/`)
| Fichier | Rôle |
|---|---|
| `v6_energy.py` | lecteur EMI direct (`WindowsEmiBackend`), `SimulatedBackend`, `EnergyReader`, `delta`/`merge_deltas`/`verify_partition`, caractérisation (latence, granularité, bruit, adéquation), `ResolutionModel`, `IdleBaseline`, `RamModel`, `describe_energy`, CLI `diagnose`/`selftest` |
| `v6_profiling.py` | `V6Profiler(Profiler)` : chronologie partitionnée ; types de classification ; `component_rows` |
| `v6_encoder_profiler.py`, `v6_decoder_profiler.py` | tables composant ↔ stages réels, `encoder_rows`, `decoder_rows` |
| `v6_simulation.py` | codec et compteur SIMULÉS (tests uniquement) |
| `test_v6_energy.py` (25), `test_v6_profiling.py` (13), `test_v6_codec_profilers.py` (21), `test_v6_mapping.py` (6) | 65 tests |
| `README_V6_CORE.md`, `V6_CODEC_MAPPING.md`, `V6_HANDOFF.md` | documentation |

## 5. Résultats vérifiés (exécutés dans mon environnement : Linux, Python 3.12, sans EMI, sans torch)
* 65 tests : 8 exécutions complètes consécutives sans échec ; compilation OK ; exécution propre à côté des vrais `profiling.py`,
  `base_codec.py`, `entropy_codec.py`.
* Table composants == noms de stages réels du codec (analyse AST des vrais fichiers), détectant composant fictif et composant manquant.
* Anciens fichiers du projet : identiques à l'archive d'origine.

## 6. Erreurs rencontrées et corrections
1. Test de bruit intermittent (≈ 3 % d'échec) : bornes statistiquement trop serrées → estimation poolée.
2. **Défaut réel** de `measure_noise` : la gigue de durée de `sleep` était comptée comme bruit de mesure → estimateur par résidu à durée
   mesurée (`E − P_moy·Δt`) + test de régression.
3. **Défaut réel** : compteur non monotone → caractérisation utilisée à tort → `adequacy()` ; statut `pending_characterisation`.

## 7. NON validé (à faire sur le PC avec le vrai matériel/codec)
* `python v6_energy.py diagnose --backend windows ...` : latence de lecture EMI, granularité, bruit, adéquation — **jamais exécuté**.
* `WindowsEmiBackend` sur le vrai périphérique (fonctions privées de CodeCarbon 3.3.2 lues dans le source, non exécutées sous Windows).
* Fonctionnement de `V6Profiler` avec le **vrai** `BaseLayerCodec` (poids réels) ; durées réelles des segments ; part des intervalles non attribués.
* Quels composants sont réellement « résolus » (dépend de la granularité mesurée) ; tolérance relative à déclarer après la pilote.
* Cadence vidéo (FPS) : introuvable dans les fichiers (séquence YUV extraite par ffmpeg ; un YUV brut n'a pas d'en-tête de cadence).
* Padding des résolutions 640×360 et 384×216 (`Utils.Alignment` non fourni) : à vérifier par un essai.

## 8. Problèmes ouverts du projet (hérités de l'audit)
P1 baseline = 1re tâche du processus et fenêtres `cc_duration_s`/`wall_s` dans `energy_profiling.py`/`run_vcm_energymap.py` (V6 les évite) ;
P2 classification `windows_emi` dans l'ancien `energy_profiling.py` ; E1/E2 non considérées comme validées ; roundtrip GOP10 et pilote
Base4 (10 images, GOP10, 3 répétitions) déclarés par l'utilisateur, résultats non fournis ; `ac_compat` à documenter (README ancien périmé).

## 9. Estimation de la campagne demandée (non mesurée)
36 configurations × 10 répétitions ≈ 58 h d'encodage+décodage (constantes V2 : 66,1 / 43,9 / 74,7 / 33,1 s par image à 768×432, mises à
l'échelle au nombre de pixels), 60–70 h avec baselines/chauffes/YOLO/qualité. À présenter à nouveau avant toute campagne.

## 10. Dernière étape terminée / prochaine action précise
**Dernière étape terminée** : noyau V6 (énergie, profilage, profilers encodeur/décodeur) + tests + README + tableau de correspondance.
**Prochaine action** (attend l'autorisation de l'utilisateur) : copier `v6/` dans `svc_code`, lancer les tests, puis
`python v6_energy.py diagnose --backend windows --out results\VCM_EnergyMap\v6\_energy_diagnostics\S1 --with-load`
(machine au repos, V4/V5.1 terminés, secteur) et m'envoyer `counter_characterisation.json`.
Ensuite seulement : modules restants (`v6_config`, `v6_pipeline_profiler`, `v6_quality_profiler`, `v6_yolo_profiler`,
`v6_power_timeline`, `v6_results`, figures, orchestrateur) en réutilisant le noyau.
