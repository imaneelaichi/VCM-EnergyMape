# VCM-EnergyMap V6 — noyau de profilage énergétique et temporel (README technique)

**Périmètre de cette livraison : le NOYAU seulement** — `v6_energy.py`, `v6_profiling.py`, `v6_encoder_profiler.py`,
`v6_decoder_profiler.py` (+ `v6_simulation.py`, réservé aux tests). Les autres modules de V6 (qualité, YOLO, pipeline global,
chronologie de puissance, CSV, figures, orchestrateur des 36 configurations) **ne sont pas encore développés** : ils le seront
après la validation de ce noyau sur votre PC.

Aucun ancien fichier du projet n'est modifié ni importé pour la mesure énergétique. V6 réutilise seulement `profiling.Profiler`
(classe de base, non modifiée) et, pour le test statique, lit `base_codec.py` et `entropy_codec.py` sans les exécuter.

---------------------------------------------------------------------------------------------------------------------------
## 1. Ce qui est mesuré, estimé, simulé ou non disponible

| Grandeur | Nature | Étiquette dans les données |
|---|---|---|
| Énergie CPU **Package** (RAPL via Windows EMI) | différence de deux lectures d'un **compteur matériel du processeur**, valeurs produites par le micrologiciel du CPU. **Pas** une mesure électrique externe, **pas** la machine entière (inclut cœurs, uncore, GPU intégré ; exclut DRAM, écran, disque, ventilateurs, alimentation) | `nature_cpu`, `scope_note` |
| PP0, PP1, DRAM | lus à part, **diagnostic seulement**, jamais ajoutés au package ni aux totaux | colonnes `diag_*_j` |
| Énergie nette | **calculée** : brute − P_repos × durée ; **valeurs négatives conservées** | `nature_net`, `net_status` |
| Énergie RAM | **modélisée** (puissance constante CodeCarbon × durée) ; net structurellement nul | `nature_ram`, `ram_net_nature` |
| Total hybride | CPU PKG (compteur) + RAM (modèle), toujours nommé « hybride » | `nature_hybrid` |
| Énergie non résolue | incertitude incompatible avec la tolérance déclarée, ou compteur non caractérisé | `energy_resolution_status`, `energy_reportable` |
| Temps de stage | `perf_counter` (`Profiler.stage`) et horloge matérielle du compteur | `time_profiler_s`, `time_emi_s`, `time_perf_s` |
| Résultats du backend simulé | **jamais une mesure** | `data_origin = "simulated"`, `energy_class` préfixé `simulated_` |

Tant qu'un rapport de validation du backend n'existe pas, `validation_status = "NOT_VALIDATED"` sur toutes les lignes.

---------------------------------------------------------------------------------------------------------------------------
## 2. Installation (Windows)

Copier les fichiers `v6_*.py` et `test_v6_*.py` dans `svc_code\` (à côté de `profiling.py`, `base_codec.py`, `entropy_codec.py`).

* Python ≥ 3.9 (`ast.unparse`), testé ici avec Python 3.12 sous Linux ; votre Python 3.10 est compatible.
* Bibliothèque standard seulement pour le noyau. Optionnels : `psutil` (contexte machine dans le diagnostic) et `codecarbon`
  (fonctions de **lecture** EMI de CodeCarbon 3.3.2, utilisées par `WindowsEmiBackend`).
* Variable `VCM_SRC_DIR` : dossier de `base_codec.py` / `entropy_codec.py` si les tests ne sont pas lancés depuis `svc_code`.

---------------------------------------------------------------------------------------------------------------------------
## 3. Architecture

```
EnergyReader(backend) ── snapshot() ──► Snapshot(compteurs, horodatages, latence)
   backend : WindowsEmiBackend (réel)  |  SimulatedBackend (tests)
V6Profiler(reader)  [hérite de profiling.Profiler]  ──► FrameEnergy = segments consécutifs (entiers exacts)
   v6_encoder_profiler / v6_decoder_profiler : table composant ↔ stages réels  ──► lignes de résultats par image
```

**Chronologie partitionnée.** À chaque frontière (début d'image, entrée/sortie d'un stage de premier niveau, fin d'image) un unique
instantané des compteurs est pris. Un segment = différence de deux instantanés consécutifs. La somme des segments est exactement
l'énergie de l'image (égalité d'entiers pWh et 100 ns, vérifiée : `FrameEnergy.check()`, ligne `frame_total.partition_exact`) :
aucun double comptage possible, aucune énergie répartie par proportion de temps.

Les appels `prof.add(...)` directs du codec (accumulateurs des boucles entrelacées) ne créent pas d'instantané : leurs temps sont
conservés comme **sous-opérations (temps seul)** rattachées à l'intervalle où ils ont eu lieu ; l'énergie n'existe que pour le bloc.
Un intervalle sans stage ni accumulateur est **non attribué** (latence d'instrumentation + code intermédiaire) : ligne `unassigned_gaps`.

---------------------------------------------------------------------------------------------------------------------------
## 4. Formules (unités : J, W, s)

```
E_brute [J]   = Δ(compteur PKG [pWh]) × 3,6e-9               (1 pWh = 3,6e-9 J)
T [s]         = Δ(horodatage matériel EMI) × 1e-7            (unités de 100 ns) ; écart à perf_counter rapporté
P_moy [W]     = E_brute / T
P_repos [W]   = Σ E / Σ T sur les fenêtres de baseline retenues (chauffe écartée, toutes les fenêtres conservées)
E_nette [J]   = E_brute − P_repos × T                         (négatifs conservés)
P_nette [W]   = E_nette / T
E_RAM [J]     = P_modèle × T ; E_RAM_nette = 0 (structurel) ; E_hybride = E_brute + E_RAM
```

---------------------------------------------------------------------------------------------------------------------------
## 5. Caractériser le compteur avant de déclarer une énergie « résolue »

Sans caractérisation : `energy_resolution_status = pending_characterisation`, `energy_reportable = False` partout.
`python v6_energy.py diagnose` mesure (machine **au repos**) :

* **latence de lecture** (médiane, p95, max) ;
* **granularité** : période de mise à jour de l'horodatage et de l'énergie, fraction de lectures périmées, plus petit incrément non nul, nombre de décréments (un compteur non monotone rend la caractérisation inadéquate) ;
* **bruit** de l'énergie à durée mesurée donnée : écart-type du résidu `E − P_moy·Δt` sur fenêtres répétées de plusieurs durées
  (la gigue de durée de `sleep` n'est pas du bruit de mesure ; `std_e_raw_j` et `std_dt_s` sont conservés), ajusté par
  `var = s0² + (s1·T)²`, au repos et, avec `--with-load`, sous une charge d'un thread.

`ResolutionModel` calcule ensuite `u_E = √(u_quantif² + u_péremption² + u_latence² + u_bruit(T)²)` (formules dans la docstring) et
compare `u_E/E` à une **tolérance relative qui n'est pas fixée par le code** : elle doit être déclarée à partir de la pilote
(`rel_tolerance=None` ⇒ statut `tolerance_unset`, incertitude calculée mais rien n'est déclaré résolu).

---------------------------------------------------------------------------------------------------------------------------
## 6. Résultats produits par image (`encoder_rows` / `decoder_rows`)

Types de lignes (`row_kind`) : `stage`, `io`, `block`, `subop_time_only`, `unassigned_gap_total`, `group`, `frame_total`.
Les groupes (ex. `z_coding`, `y_coding`, `hyper_prior_path`) sont des sommes **exactes** de segments contigus (intervalles
intermédiaires inclus, `n_gaps_included`) : ils permettent une énergie fiable à un niveau supérieur quand les composants sont trop courts.

Colonnes principales : `frame_ordinal, frame_idx, frame_type, direction, phase` (init/warmup/measured), `branch` (I, M mouvement,
R résiduel), `component, pipeline_stage, code_ref, time_profiler_s, time_emi_s, time_perf_s, energy_cpu_pkg_gross_j,
power_cpu_pkg_avg_w, energy_cpu_pkg_net_j, power_cpu_pkg_net_avg_w, p_idle_w_used, energy_resolution_status, energy_u_j,
energy_u_rel, energy_reportable, energy_class, energy_ram_modelled_j, energy_ram_net_j, energy_total_hybrid_j, diag_*_j,
subtimes_json, unattributed_s, partition_exact, assigned_energy_fraction, unassigned_energy_fraction, data_origin,
validation_status` + le dictionnaire `context` posé sur `V6Profiler.context` (checkpoint, résolution, GOP, répétition…).

Correspondance complète composants ↔ fonctions : voir `V6_CODEC_MAPPING.md`.

---------------------------------------------------------------------------------------------------------------------------
## 7. Particularités du codec réel (à connaître pour interpréter les résultats)

* **Pas de composant « calcul du résidu »** : le résiduel est codé de façon conditionnelle (`R_analysis` …).
* **Pas de composant « raffinement »** au décodage : il est dans `motion_compensation` (`MCNet`).
* `*_cond_net` = hyper-synthèse (+ prior temporel pour M/R). `*_synthesis` à l'encodeur = reconstruction locale.
* Modélisation probabiliste et codage entropique de **y** sont entrelacés à chaque position/bloc : **temps séparés, énergie du bloc entier**.
* Le calcul de bits estimés (diagnostic) est inclus dans `*_y_quantize` et dans la boucle de l'image I : non retirable sans modifier le codec.
* La déquantification de y (image I) n'a pas de stage : elle est dans l'intervalle du bloc (part non attribuée).
* `motion_prediction` n'existe qu'à partir de la 2e image P d'un GOP ; avec GOP = 2 il n'apparaît jamais.

---------------------------------------------------------------------------------------------------------------------------
## 8. Tests — trois niveaux, jamais confondus

| Niveau | Fichiers | Statut |
|---|---|---|
| **Logiciel** (logique pure) | `test_v6_energy.py` (25), `test_v6_codec_profilers.py` (21, table et politique d'énergie) | **65 tests, exécutés ici : 8 exécutions complètes consécutives sans échec** (après la dernière modification) |
| **Simulé** (profileur réel + codec/compteur SIMULÉS à puissance connue) | `test_v6_profiling.py` (13), `test_v6_codec_profilers.py` | idem |
| **Statique contre le vrai code** | `test_v6_mapping.py` (6) : table == noms de stages réels de `base_codec.py` / `entropy_codec.py` ; testé aussi par mutation (composant fictif ou manquant ⇒ échec) | exécuté ici sur les fichiers de l'archive auditée |
| **Matériel réel** | `python v6_energy.py diagnose` (latence, granularité, bruit) | **NON EXÉCUTÉ** : à faire sur votre PC |

Défauts trouvés et corrigés pendant les tests : (1) un test de bruit intermittent (statistiquement trop serré) ; (2) **un défaut de
`measure_noise`** : la gigue de durée de `sleep` était comptée comme bruit (surestimation, forte sous Windows où le timer par défaut
vaut ≈ 15 ms) ; corrigé par le résidu à durée mesurée, avec un test de régression ; (3) un compteur **non monotone** produisait une caractérisation utilisée à tort : elle est maintenant déclarée
**inadéquate** (`CounterCharacterization.adequacy()`) et plus aucune énergie n'est alors déclarée résolue (alerte dans les notes et dans le JSON).

---------------------------------------------------------------------------------------------------------------------------
## 9. Commandes PowerShell

```powershell
cd <dossier svc_code>
conda activate svc_env_hp
python -m py_compile v6_energy.py v6_profiling.py v6_encoder_profiler.py v6_decoder_profiler.py v6_simulation.py
python -m unittest test_v6_energy test_v6_profiling test_v6_codec_profilers test_v6_mapping -v
python v6_energy.py selftest          # backend SIMULÉ : vérifie le chemin de code, ne décrit aucun matériel
```

Diagnostic matériel (**à exécuter seulement après votre autorisation**, V4/V5.1 terminés, secteur branché, applications fermées ;
durée d'après les paramètres, non mesurée : ≈ 2 min avec `--with-load`) :

```powershell
python v6_energy.py diagnose --backend windows --out results\VCM_EnergyMap\v6\_energy_diagnostics\S1 --with-load
```
Le dossier de sortie doit être nouveau (refus s'il n'est pas vide). Le fichier `counter_characterisation.json` sera chargé par
`ResolutionModel(CounterCharacterization.load(...), rel_tolerance=None)`.

Exemple d'utilisation avec le codec (**illustration non exécutée avec le vrai codec**) :

```python
from v6_energy import WindowsEmiBackend, EnergyReader, measure_idle, RamModel
from v6_profiling import V6Profiler
from v6_encoder_profiler import encoder_rows
reader = EnergyReader(WindowsEmiBackend())
prof = V6Profiler(reader); prof.context = {"checkpoint": "base_1", "resolution": "768x432", "gop": 8, "repetition": 0}
with prof.frame(i, "I" if i % gop == 0 else "P", "enc"):
    r = codec.encode_frame(x, i, gop, prof)          # BaseLayerCodec existant, inchangé
rows = encoder_rows(prof.energy_frames[-1], baseline=measure_idle(reader, 10, 5), ram=RamModel(P_modele_w, "source"))
```

---------------------------------------------------------------------------------------------------------------------------
## 10. Limites connues

1. `WindowsEmiBackend` utilise les fonctions **privées** `list_emi_device_paths`, `_read_device_channels`, `_read_device_measurements`
   de CodeCarbon 3.3.2 (lues dans le code source, testées ici seulement avec un module simulé) : à confirmer sur votre PC ; une autre
   version de CodeCarbon peut les changer (le backend refuse alors explicitement).
2. Chaque lecture ouvre et ferme le périphérique EMI : latence **inconnue** tant que `diagnose` n'a pas tourné.
3. La granularité d'actualisation du compteur EMI est inconnue : elle décidera quels composants sont énergétiquement résolus.
4. Le bruit est caractérisé au repos (et sous 1 thread) : il peut être différent sous la charge VCM réelle ; à recaractériser avec la pilote.
5. Le compteur PKG est une estimation du micrologiciel du CPU : sa cohérence interne peut être étudiée, sa précision absolue n'est pas démontrée.
6. Les instantanés eux-mêmes consomment du temps et un peu d'énergie (≈ 2 par stage) : mesurable avec `V6Profiler.overhead_summary()`
   et visible dans les intervalles non attribués.
7. Résolution de timer de Windows : les durées `sleep` du diagnostic fluctuent ; l'estimateur de bruit en tient compte (§5).
8. Non validé : comportement avec le **vrai** codec (poids réels) — le test de la table est statique ; l'exécution réelle reste à faire.

---------------------------------------------------------------------------------------------------------------------------
## 11. Reproductibilité

Chaque ligne porte l'origine (`data_origin`), le statut de validation, les natures, la référence de code, le contexte de l'expérience.
`diagnose` écrit l'environnement (OS, Python, version de CodeCarbon, plan d'alimentation, batterie, charge CPU 1 s). Aucun résultat
précédent n'est lu ni écrasé ; les dossiers de sortie existants sont refusés.
