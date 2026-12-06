# -*- coding: utf-8 -*-
"""
v6_decoder_profiler.py -- VCM-EnergyMap V6 : table de correspondance du DÉCODEUR (composants scientifiques <-> fonctions
réelles de `base_codec.py` / `entropy_codec.py`) et production des lignes de résultats d'une image décodée.

Références (fichier, ligne) : fichiers audités (`vcm_energymap_bitstream_patch.zip`). Les NOMS de stages sont vérifiés
contre le code source par `test_v6_mapping.py`.

PARTICULARITÉS DE L'ARCHITECTURE RÉELLE
  * Le décodeur n'a PAS de réseau d'estimation de mouvement (`MENet` absent, base_codec.py l. 13, 49).
  * Pas d'étape « raffinement » séparée : l'amélioration de la compensation est dans `motion_compensation`
    (`MCNet` dans `_motion_compensation`, l. 197-203).
  * Pas d'opération « calcul du résidu » : le résiduel est décodé de façon conditionnelle (`R_*`, `_dec_tp` l. 182-195) et
    ajouté par la synthèse (`R_synthesis`).
  * `*_cond_net` = hyper-synthèse (+ prior temporel pour M/R).
  * Décodage entropique de y :
      - image I : `decode_context_gmm` (entropy_codec.py l. 325-345) : réseau de contexte, pmf et décodage range ENTRELACÉS
        à chaque position (l. 332-336), accumulateurs `I_y_context_net`, `I_y_pmf`, `I_y_rangedecode`. La déquantification
        de y n'a PAS de stage dans ce chemin (l. 343) : elle est dans l'intervalle du bloc (part « non attribuée »).
      - images P (M, R) : `decode_gaussian` (l. 234-262) : accumulateurs `*_y_pmf`, `*_y_rangedecode`, puis stage
        `*_y_dequantize`.
    L'énergie n'est attribuée qu'au BLOC (`y_entropy_block`) ; les sous-opérations ne reçoivent que des temps.
  * La lecture du bitstream (`bitstream_read`) et l'écriture PNG (`image_write`) sont des stages de l'APPELANT
    (profiling.IO_STAGES) : ils sont reconnus par `IO_SPECS` s'ils sont exécutés dans l'image avec le même profileur.
"""
from __future__ import annotations

from typing import List, Optional

import v6_energy_v61 as E
from v6_profiling import (BlockSpec, CodecMapping, ComponentSpec, FrameEnergy, GroupSpec, component_rows)

BC = "base_codec.py"
EC = "entropy_codec.py"

_PREF = f"{BC}: _dec_hp l.173-180 / _dec_tp l.182-195"
_REFS = {"I": {"cond_net": f"{BC}: decode_frame l.265", "synthesis": f"{BC}: decode_frame l.268"},
         "P": {"cond_net": _PREF, "synthesis": _PREF}}


def _branch_specs(tag: str) -> dict:
    lib = {"I": "image intra", "M": "mouvement", "R": "résiduel (décodage conditionnel)"}[tag]
    r = _REFS["I" if tag == "I" else "P"]
    s = {
        f"{tag}_z_pmf": ComponentSpec("z_probability_model", tag, "decoding", "modélisation probabiliste de z (pmf du prior factorisé)",
                                      f"{EC}: decode_factorized l.164"),
        f"{tag}_z_rangedecode": ComponentSpec("z_entropy_decoding", tag, "decoding", "décodage entropique de z (range decoder)",
                                              f"{EC}: decode_factorized l.166"),
        f"{tag}_z_dequantize": ComponentSpec("z_dequantize", tag, "decoding", "déquantification de z",
                                             f"{EC}: decode_factorized l.171"),
        f"{tag}_cond_net": ComponentSpec("hyper_synthesis", tag, "decoding",
                                         "hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y)", r["cond_net"]),
        f"{tag}_synthesis": ComponentSpec("synthesis", tag, "decoding", f"synthèse ({lib})", r["synthesis"]),
    }
    if tag != "I":
        s[f"{tag}_y_dequantize"] = ComponentSpec("y_dequantize", tag, "decoding", "déquantification de y (après la boucle)",
                                                 f"{EC}: decode_gaussian l.255")
    return s


def _groups(tag: str) -> List[GroupSpec]:
    g = [
        GroupSpec("z_decoding", tag, ("z_probability_model", "z_entropy_decoding", "z_dequantize"),
                  "modélisation + décodage entropique + déquantification de z"),
        GroupSpec("hyper_prior_path", tag, ("z_probability_model", "z_entropy_decoding", "z_dequantize", "hyper_synthesis"),
                  "chemin de l'hyper-prior (de la pmf de z à l'hyper-synthèse)"),
    ]
    if tag == "I":
        g.append(GroupSpec("bitstream_to_latents", tag, ("z_probability_model", "z_entropy_decoding", "z_dequantize",
                                                         "hyper_synthesis", "y_entropy_block"),
                           "du flux binaire aux latents (avant la synthèse)"))
    else:
        g.append(GroupSpec("bitstream_to_latents", tag, ("z_probability_model", "z_entropy_decoding", "z_dequantize",
                                                         "hyper_synthesis", "y_entropy_block", "y_dequantize"),
                           "du flux binaire aux latents déquantifiés (avant la synthèse)"))
    return g


def build_decoder_mapping() -> CodecMapping:
    stages = {}
    stages["align"] = ComponentSpec("align", "-", "preprocessing", "alignement (padding), image P seulement, DANS le codec",
                                    f"{BC}: decode_frame l.276")
    stages["crop_clamp"] = ComponentSpec("crop_clamp", "-", "postprocessing", "rognage et saturation de l'image reconstruite",
                                         f"{BC}: decode_frame l.272 (I) / l.289 (P)")
    stages["motion_prediction"] = ComponentSpec("motion_prediction", "-", "decoding",
                                                "prédiction du mouvement (à partir de la 2e image P d'un GOP)",
                                                f"{BC}: decode_frame l.281")
    stages["motion_compensation"] = ComponentSpec("motion_compensation", "-", "decoding",
                                                  "compensation de mouvement (rééchantillonnage + réseau MC)",
                                                  f"{BC}: _motion_compensation l.197-203 ; decode_frame l.286")
    for tag in ("I", "M", "R"):
        stages.update(_branch_specs(tag))
    blocks = [
        BlockSpec("y_entropy_block", "I", "decoding",
                  "boucle entrelacée par position : réseau de contexte + pmf + décodage range (+ déquantification sans stage)",
                  f"{EC}: decode_context_gmm l.325-345 (boucle l.332-336, accumulateurs l.339-342)",
                  (("context_net", "I_y_context_net"), ("probability_pmf", "I_y_pmf"), ("entropy_decoding", "I_y_rangedecode"))),
    ]
    for tag in ("M", "R"):
        blocks.append(BlockSpec("y_entropy_block", tag, "decoding",
                                "boucle entrelacée par blocs : pmf + décodage range de y",
                                f"{EC}: decode_gaussian l.234-262 (accumulateurs l.253-254)",
                                (("probability_pmf", f"{tag}_y_pmf"), ("entropy_decoding", f"{tag}_y_rangedecode"))))
    groups: List[GroupSpec] = []
    for tag in ("I", "M", "R"):
        groups += _groups(tag)
    return CodecMapping("dec", stages, blocks, groups)


DECODER_MAPPING = build_decoder_mapping()


def decoder_rows(fe: FrameEnergy, *, baseline: Optional[E.IdleBaseline] = None,
                 resolution: Optional[E.ResolutionModel] = None, ram: Optional[E.RamModel] = None,
                 validation_status: str = E.VALIDATION_DEFAULT, extra: Optional[dict] = None) -> List[dict]:
    """Lignes de résultats d'UNE image décodée. `fe.direction` doit être 'dec'."""
    if fe.direction != "dec":
        raise ValueError(f"decoder_rows attend direction='dec', reçu {fe.direction!r}")
    return component_rows(fe, DECODER_MAPPING, baseline=baseline, resolution=resolution, ram=ram,
                          validation_status=validation_status, extra=extra)
