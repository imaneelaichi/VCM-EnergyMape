# V6 — Correspondance composants scientifiques ↔ fonctions réelles du codec

Généré à partir de `v6_encoder_profiler.ENCODER_MAPPING` et `v6_decoder_profiler.DECODER_MAPPING` (mêmes tables que le code).
Références : fichiers **audités** (`vcm_energymap_bitstream_patch.zip` : `base_codec.py`, `entropy_codec.py`, `bitstream.py`, `profiling.py`).
**Vérifiée automatiquement** : `test_v6_mapping.py` analyse (AST) le vrai `base_codec.py` et `entropy_codec.py` et exige que les noms
de stages et d'accumulateurs exécutables soient EXACTEMENT ceux des tables ci-dessous (aucun oubli, aucun composant fictif ;
29 stages encodeur, 21 stages décodeur). Dernier contrôle : sur les fichiers de l'archive auditée, tests passés.

## 1. Les composants demandés dans la mission ↔ la réalité du code

### Encodeur image I
| Composant demandé | Réalité dans le code | Énergie |
|---|---|---|
| Transformée d'analyse | stage `I_analysis` | segment |
| Hyper-analyse | stage `I_hyper_analysis` | segment |
| Modélisation probabiliste | z : stage `I_z_pmf` ; y : sous-opérations `I_y_context_net` et `I_y_pmf` **entrelacées** dans `encode_context_gmm` | z : segment ; y : **temps seul** |
| Quantification | stages `I_z_quantize` et `I_y_quantize` (ce dernier inclut un calcul de bits estimés diagnostique, non retirable) | segment |
| Codage entropique | z : stage `I_z_rangecode` ; y : sous-opération `I_y_rangecode` entrelacée | z : segment ; y : **temps seul** |
| Hyper-synthèse | stage `I_cond_net` | segment |
| (non demandé) reconstruction locale | stage `I_synthesis` (décodeur embarqué, référence de l'image suivante) | segment |

### Encodeur image P
| Composant demandé | Réalité dans le code |
|---|---|
| Estimation du mouvement | stage `motion_estimation` (encodeur seulement) |
| Prédiction et compensation du mouvement | `motion_prediction` (uniquement si p_order > 1, c.-à-d. à partir de la 2e image P d'un GOP) ; `motion_compensation` (rééchantillonnage + `MCNet`) |
| **Calcul du résidu** | **N'EXISTE PAS comme opération séparée** : le résiduel est codé de façon conditionnelle (`_enc_tp(self.Residual, x_al, mc, mc, mc)`, base_codec.py l. 245). Il est contenu dans les stages `R_*`, en particulier `R_analysis`. Aucun composant n'a été créé. |
| Analyse du résiduel | stage `R_analysis` |
| Modélisation probabiliste | z : `M_z_pmf`, `R_z_pmf` (stages) ; y : sous-opération `*_y_pmf` entrelacée (temps seul) |
| Quantification mouvement / résiduel | `M_z_quantize`, `M_y_quantize`, `R_z_quantize`, `R_y_quantize` |
| Codage entropique mouvement / résiduel | z : `M_z_rangecode`, `R_z_rangecode` (stages) ; y : sous-opération `*_y_rangecode` entrelacée (temps seul) |
| Hyper-synthèse | `M_cond_net`, `R_cond_net` (aussi prior temporel et agrégation de paramètres) |
| (non demandé) | `align`, `crop_clamp`, `M_synthesis`, `R_synthesis` (reconstruction locale) |

### Décodeur image I
| Composant demandé | Réalité dans le code |
|---|---|
| Lecture du bitstream | stage `bitstream_read` de l'**appelant** (profiling.IO_STAGES), pas du codec |
| Décodage entropique | z : stage `I_z_rangedecode` ; y : sous-opération `I_y_rangedecode` entrelacée (temps seul) |
| Déquantification | z : stage `I_z_dequantize` ; y : **pas de stage** dans le chemin contexte (entropy_codec.py l. 343) → incluse dans l'intervalle du bloc (part « non attribuée ») |
| Reconstruction des latents | bloc `y_entropy_block` (boucle entrelacée) |
| Hyper-synthèse | stage `I_cond_net` |
| Synthèse de l'image | stage `I_synthesis` |

### Décodeur image P
| Composant demandé | Réalité dans le code |
|---|---|
| Décodage entropique du mouvement / du résiduel | z : `M_z_rangedecode`, `R_z_rangedecode` ; y : sous-opérations `*_y_rangedecode` (temps seul) |
| Déquantification | `M_z_dequantize`, `R_z_dequantize`, `M_y_dequantize`, `R_y_dequantize` |
| Reconstruction du mouvement | `M_synthesis` |
| Compensation du mouvement | `motion_compensation` (+ `motion_prediction` si p_order > 1) |
| **Raffinement** | **Pas de réseau de raffinement séparé** : le raffinement de la compensation est dans `motion_compensation` (`MCNet`). Aucun composant créé. |
| Reconstruction finale | `R_synthesis` puis `crop_clamp` |
| Estimation du mouvement | **absente** du décodeur (`MENet` non instancié) |

## 2. Table des stages de l'ENCODEUR
| Stage du codec | Branche | Composant V6 | Étape | Description | Référence (fichiers audités) | Énergie |
|---|---|---|---|---|---|---|
| `align` | - | `align` | preprocessing | alignement (padding) de l'image, DANS le codec | base_codec.py: encode_frame l.211 (I) / l.231 (P) -> self.align.align | segment, si résolue |
| `crop_clamp` | - | `crop_clamp` | postprocessing | rognage et saturation de la reconstruction locale | base_codec.py: encode_frame l.226 (I) / l.247 (P) | segment, si résolue |
| `motion_compensation` | - | `motion_compensation` | encoding | compensation de mouvement (rééchantillonnage + réseau MC) | base_codec.py: _motion_compensation l.197-203 | segment, si résolue |
| `motion_estimation` | - | `motion_estimation` | encoding | estimation du mouvement (réseau de flot) | base_codec.py: encode_frame l.236 (encodeur seulement) | segment, si résolue |
| `motion_prediction` | - | `motion_prediction` | encoding | prédiction du mouvement (à partir de la 2e image P d'un GOP) | base_codec.py: encode_frame l.239 | segment, si résolue |
| `I_analysis` | I | `analysis` | encoding | transformée d'analyse (image intra) | base_codec.py: encode_frame l.214 | segment, si résolue |
| `I_cond_net` | I | `hyper_synthesis` | encoding | hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y) | base_codec.py: encode_frame l.219 | segment, si résolue |
| `I_hyper_analysis` | I | `hyper_analysis` | encoding | hyper-analyse (image intra) | base_codec.py: encode_frame l.216 | segment, si résolue |
| `I_synthesis` | I | `local_reconstruction` | encoding | reconstruction locale de l'encodeur (référence de l'image suivante) | base_codec.py: encode_frame l.222 | segment, si résolue |
| `I_y_quantize` | I | `y_quantize` | encoding | quantification de y (inclut le calcul de bits estimés diagnostiques) | entropy_codec.py: encode_context_gmm l.291 | segment, si résolue |
| `I_z_pmf` | I | `z_probability_model` | encoding | modélisation probabiliste de z (pmf du prior factorisé) | entropy_codec.py: encode_factorized l.146 | segment, si résolue |
| `I_z_quantize` | I | `z_quantize` | encoding | quantification de l'hyper-latent z | entropy_codec.py: encode_factorized l.141 | segment, si résolue |
| `I_z_rangecode` | I | `z_entropy_coding` | encoding | codage entropique de z (range coder) | entropy_codec.py: encode_factorized l.150 | segment, si résolue |
| `M_analysis` | M | `analysis` | encoding | transformée d'analyse (mouvement) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `M_cond_net` | M | `hyper_synthesis` | encoding | hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `M_hyper_analysis` | M | `hyper_analysis` | encoding | hyper-analyse (mouvement) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `M_synthesis` | M | `local_reconstruction` | encoding | reconstruction locale de l'encodeur (référence de l'image suivante) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `M_y_quantize` | M | `y_quantize` | encoding | quantification de y (inclut le calcul de bits estimés diagnostiques) | entropy_codec.py: encode_gaussian l.205 | segment, si résolue |
| `M_z_pmf` | M | `z_probability_model` | encoding | modélisation probabiliste de z (pmf du prior factorisé) | entropy_codec.py: encode_factorized l.146 | segment, si résolue |
| `M_z_quantize` | M | `z_quantize` | encoding | quantification de l'hyper-latent z | entropy_codec.py: encode_factorized l.141 | segment, si résolue |
| `M_z_rangecode` | M | `z_entropy_coding` | encoding | codage entropique de z (range coder) | entropy_codec.py: encode_factorized l.150 | segment, si résolue |
| `R_analysis` | R | `analysis` | encoding | transformée d'analyse (résiduel (codage conditionnel)) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `R_cond_net` | R | `hyper_synthesis` | encoding | hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `R_hyper_analysis` | R | `hyper_analysis` | encoding | hyper-analyse (résiduel (codage conditionnel)) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `R_synthesis` | R | `local_reconstruction` | encoding | reconstruction locale de l'encodeur (référence de l'image suivante) | base_codec.py: _enc_hp l.140-148 / _enc_tp l.153-170 | segment, si résolue |
| `R_y_quantize` | R | `y_quantize` | encoding | quantification de y (inclut le calcul de bits estimés diagnostiques) | entropy_codec.py: encode_gaussian l.205 | segment, si résolue |
| `R_z_pmf` | R | `z_probability_model` | encoding | modélisation probabiliste de z (pmf du prior factorisé) | entropy_codec.py: encode_factorized l.146 | segment, si résolue |
| `R_z_quantize` | R | `z_quantize` | encoding | quantification de l'hyper-latent z | entropy_codec.py: encode_factorized l.141 | segment, si résolue |
| `R_z_rangecode` | R | `z_entropy_coding` | encoding | codage entropique de z (range coder) | entropy_codec.py: encode_factorized l.150 | segment, si résolue |

### Blocs entrelacés (encodeur)
| Branche | Bloc | Accumulateurs du codec → sous-opérations (TEMPS seul) | Référence | Énergie |
|---|---|---|---|---|
| I | `y_entropy_block` | `I_y_context_net` → context_net, `I_y_pmf` → probability_pmf, `I_y_rangecode` → entropy_coding | entropy_codec.py: encode_context_gmm l.285-322 (boucle l.303-311, accumulateurs l.314-316) | **bloc entier seulement** |
| M | `y_entropy_block` | `M_y_pmf` → probability_pmf, `M_y_rangecode` → entropy_coding | entropy_codec.py: encode_gaussian l.201-231 (boucle l.217-222, accumulateurs l.225-226) | **bloc entier seulement** |
| R | `y_entropy_block` | `R_y_pmf` → probability_pmf, `R_y_rangecode` → entropy_coding | entropy_codec.py: encode_gaussian l.201-231 (boucle l.217-222, accumulateurs l.225-226) | **bloc entier seulement** |

### Groupes contigus (encodeur) — énergie = somme exacte des segments entre le premier et le dernier membre, intervalles intermédiaires inclus
| Branche | Groupe | Membres (ordre) | Description |
|---|---|---|---|
| I | `z_coding` | z_quantize, z_probability_model, z_entropy_coding | quantification + modélisation + codage entropique de z |
| I | `hyper_prior_path` | hyper_analysis, z_quantize, z_probability_model, z_entropy_coding, hyper_synthesis | chemin de l'hyper-prior (de l'hyper-analyse à l'hyper-synthèse) |
| I | `y_coding` | y_quantize, y_entropy_block | quantification + bloc entropique de y |
| I | `analysis_to_bitstream` | analysis, hyper_analysis, z_quantize, z_probability_model, z_entropy_coding, hyper_synthesis, y_quantize, y_entropy_block | de l'analyse à l'émission complète du flux (hors reconstruction locale) |
| M | `z_coding` | z_quantize, z_probability_model, z_entropy_coding | quantification + modélisation + codage entropique de z |
| M | `hyper_prior_path` | hyper_analysis, z_quantize, z_probability_model, z_entropy_coding, hyper_synthesis | chemin de l'hyper-prior (de l'hyper-analyse à l'hyper-synthèse) |
| M | `y_coding` | y_quantize, y_entropy_block | quantification + bloc entropique de y |
| M | `analysis_to_bitstream` | analysis, hyper_analysis, z_quantize, z_probability_model, z_entropy_coding, hyper_synthesis, y_quantize, y_entropy_block | de l'analyse à l'émission complète du flux (hors reconstruction locale) |
| R | `z_coding` | z_quantize, z_probability_model, z_entropy_coding | quantification + modélisation + codage entropique de z |
| R | `hyper_prior_path` | hyper_analysis, z_quantize, z_probability_model, z_entropy_coding, hyper_synthesis | chemin de l'hyper-prior (de l'hyper-analyse à l'hyper-synthèse) |
| R | `y_coding` | y_quantize, y_entropy_block | quantification + bloc entropique de y |
| R | `analysis_to_bitstream` | analysis, hyper_analysis, z_quantize, z_probability_model, z_entropy_coding, hyper_synthesis, y_quantize, y_entropy_block | de l'analyse à l'émission complète du flux (hors reconstruction locale) |

## 3. Table des stages du DÉCODEUR
| Stage du codec | Branche | Composant V6 | Étape | Description | Référence (fichiers audités) | Énergie |
|---|---|---|---|---|---|---|
| `align` | - | `align` | preprocessing | alignement (padding), image P seulement, DANS le codec | base_codec.py: decode_frame l.276 | segment, si résolue |
| `crop_clamp` | - | `crop_clamp` | postprocessing | rognage et saturation de l'image reconstruite | base_codec.py: decode_frame l.272 (I) / l.289 (P) | segment, si résolue |
| `motion_compensation` | - | `motion_compensation` | decoding | compensation de mouvement (rééchantillonnage + réseau MC) | base_codec.py: _motion_compensation l.197-203 ; decode_frame l.286 | segment, si résolue |
| `motion_prediction` | - | `motion_prediction` | decoding | prédiction du mouvement (à partir de la 2e image P d'un GOP) | base_codec.py: decode_frame l.281 | segment, si résolue |
| `I_cond_net` | I | `hyper_synthesis` | decoding | hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y) | base_codec.py: decode_frame l.265 | segment, si résolue |
| `I_synthesis` | I | `synthesis` | decoding | synthèse (image intra) | base_codec.py: decode_frame l.268 | segment, si résolue |
| `I_z_dequantize` | I | `z_dequantize` | decoding | déquantification de z | entropy_codec.py: decode_factorized l.171 | segment, si résolue |
| `I_z_pmf` | I | `z_probability_model` | decoding | modélisation probabiliste de z (pmf du prior factorisé) | entropy_codec.py: decode_factorized l.164 | segment, si résolue |
| `I_z_rangedecode` | I | `z_entropy_decoding` | decoding | décodage entropique de z (range decoder) | entropy_codec.py: decode_factorized l.166 | segment, si résolue |
| `M_cond_net` | M | `hyper_synthesis` | decoding | hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y) | base_codec.py: _dec_hp l.173-180 / _dec_tp l.182-195 | segment, si résolue |
| `M_synthesis` | M | `synthesis` | decoding | synthèse (mouvement) | base_codec.py: _dec_hp l.173-180 / _dec_tp l.182-195 | segment, si résolue |
| `M_y_dequantize` | M | `y_dequantize` | decoding | déquantification de y (après la boucle) | entropy_codec.py: decode_gaussian l.255 | segment, si résolue |
| `M_z_dequantize` | M | `z_dequantize` | decoding | déquantification de z | entropy_codec.py: decode_factorized l.171 | segment, si résolue |
| `M_z_pmf` | M | `z_probability_model` | decoding | modélisation probabiliste de z (pmf du prior factorisé) | entropy_codec.py: decode_factorized l.164 | segment, si résolue |
| `M_z_rangedecode` | M | `z_entropy_decoding` | decoding | décodage entropique de z (range decoder) | entropy_codec.py: decode_factorized l.166 | segment, si résolue |
| `R_cond_net` | R | `hyper_synthesis` | decoding | hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y) | base_codec.py: _dec_hp l.173-180 / _dec_tp l.182-195 | segment, si résolue |
| `R_synthesis` | R | `synthesis` | decoding | synthèse (résiduel (décodage conditionnel)) | base_codec.py: _dec_hp l.173-180 / _dec_tp l.182-195 | segment, si résolue |
| `R_y_dequantize` | R | `y_dequantize` | decoding | déquantification de y (après la boucle) | entropy_codec.py: decode_gaussian l.255 | segment, si résolue |
| `R_z_dequantize` | R | `z_dequantize` | decoding | déquantification de z | entropy_codec.py: decode_factorized l.171 | segment, si résolue |
| `R_z_pmf` | R | `z_probability_model` | decoding | modélisation probabiliste de z (pmf du prior factorisé) | entropy_codec.py: decode_factorized l.164 | segment, si résolue |
| `R_z_rangedecode` | R | `z_entropy_decoding` | decoding | décodage entropique de z (range decoder) | entropy_codec.py: decode_factorized l.166 | segment, si résolue |

### Blocs entrelacés (décodeur)
| Branche | Bloc | Accumulateurs du codec → sous-opérations (TEMPS seul) | Référence | Énergie |
|---|---|---|---|---|
| I | `y_entropy_block` | `I_y_context_net` → context_net, `I_y_pmf` → probability_pmf, `I_y_rangedecode` → entropy_decoding | entropy_codec.py: decode_context_gmm l.325-345 (boucle l.332-336, accumulateurs l.339-342) | **bloc entier seulement** |
| M | `y_entropy_block` | `M_y_pmf` → probability_pmf, `M_y_rangedecode` → entropy_decoding | entropy_codec.py: decode_gaussian l.234-262 (accumulateurs l.253-254) | **bloc entier seulement** |
| R | `y_entropy_block` | `R_y_pmf` → probability_pmf, `R_y_rangedecode` → entropy_decoding | entropy_codec.py: decode_gaussian l.234-262 (accumulateurs l.253-254) | **bloc entier seulement** |

### Groupes contigus (décodeur)
| Branche | Groupe | Membres (ordre) | Description |
|---|---|---|---|
| I | `z_decoding` | z_probability_model, z_entropy_decoding, z_dequantize | modélisation + décodage entropique + déquantification de z |
| I | `hyper_prior_path` | z_probability_model, z_entropy_decoding, z_dequantize, hyper_synthesis | chemin de l'hyper-prior (de la pmf de z à l'hyper-synthèse) |
| I | `bitstream_to_latents` | z_probability_model, z_entropy_decoding, z_dequantize, hyper_synthesis, y_entropy_block | du flux binaire aux latents (avant la synthèse) |
| M | `z_decoding` | z_probability_model, z_entropy_decoding, z_dequantize | modélisation + décodage entropique + déquantification de z |
| M | `hyper_prior_path` | z_probability_model, z_entropy_decoding, z_dequantize, hyper_synthesis | chemin de l'hyper-prior (de la pmf de z à l'hyper-synthèse) |
| M | `bitstream_to_latents` | z_probability_model, z_entropy_decoding, z_dequantize, hyper_synthesis, y_entropy_block, y_dequantize | du flux binaire aux latents déquantifiés (avant la synthèse) |
| R | `z_decoding` | z_probability_model, z_entropy_decoding, z_dequantize | modélisation + décodage entropique + déquantification de z |
| R | `hyper_prior_path` | z_probability_model, z_entropy_decoding, z_dequantize, hyper_synthesis | chemin de l'hyper-prior (de la pmf de z à l'hyper-synthèse) |
| R | `bitstream_to_latents` | z_probability_model, z_entropy_decoding, z_dequantize, hyper_synthesis, y_entropy_block, y_dequantize | du flux binaire aux latents déquantifiés (avant la synthèse) |

## 4. Stages d'entrées/sorties de l'appelant (reconnus s'ils sont exécutés dans l'image avec le même profileur)
| Stage (appelant) | Composant | Étape | Référence |
|---|---|---|---|
| `image_read` | `image_read` | preprocessing | test_base_profiled.py / appelant : stage image_read |
| `image_decode_png` | `image_decode_png` | preprocessing | profiling.IO_STAGES |
| `preprocess_to_tensor` | `preprocess_to_tensor` | preprocessing | test_base_profiled.py / appelant : stage preprocess_to_tensor |
| `bitstream_write` | `bitstream_write` | bitstream_io | bitstream.BitstreamWriter.add_frame |
| `bitstream_read` | `bitstream_read` | bitstream_io | bitstream.BitstreamReader.next_frame |
| `image_write` | `image_write` | postprocessing | test_base_profiled._save_png |

## 5. Politique d'énergie (rappel)
* **segment** : énergie du compteur matériel CPU PKG entre l'entrée et la sortie du stage, déclarée « résolue » seulement si le compteur a été caractérisé ET si l'incertitude relative ≤ tolérance déclarée (sinon `unresolved` / `pending_characterisation`, valeur brute conservée mais non publiable) ;
* **bloc entier seulement** : intervalle entre deux stages contenant des accumulateurs `prof.add` ; ses sous-opérations n'ont que des temps ;
* **intervalles non attribués** : aucun stage ni accumulateur (latence d'instrumentation + code intermédiaire) : ligne `unassigned_gaps`, jamais redistribués ;
* l'énergie des sous-opérations entrelacées n'est **jamais** déduite par répartition proportionnelle au temps.
