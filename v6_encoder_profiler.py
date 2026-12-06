# -*- coding: utf-8 -*-
"""
v6_encoder_profiler.py -- VCM-EnergyMap V6 : table de correspondance de l'ENCODEUR (composants scientifiques <-> fonctions
réelles de `base_codec.py` / `entropy_codec.py`) et production des lignes de résultats d'une image encodée.

Les références (fichier, ligne) sont celles des fichiers AUDITÉS (archive `vcm_energymap_bitstream_patch.zip`). La
cohérence des NOMS de stages avec le code source est vérifiée par `test_v6_mapping.py` (aucun composant fictif).

PARTICULARITÉS DE L'ARCHITECTURE RÉELLE (à ne pas ignorer)
  * Il n'existe PAS d'opération autonome « calcul du résidu » : le résiduel est codé de façon CONDITIONNELLE
    (`_enc_tp(self.Residual, x_al, mc, mc, mc)`, base_codec.py l. 245) ; il fait partie des stages `R_*`, en particulier `R_analysis`.
  * « Hyper-synthèse » = stage `*_cond_net` (`m.hyper_synthesis` ; + prior temporel et agrégation de paramètres pour M/R).
  * `*_synthesis` dans l'ENCODEUR est la reconstruction locale (décodeur embarqué) nécessaire à la référence de l'image suivante.
  * Chemin entropique de y :
      - image I : `encode_context_gmm` (entropy_codec.py l. 285-322) : réseau de contexte, pmf et range coder ENTRELACÉS à
        chaque position (l. 303-311) ; temps séparés par accumulateurs (`I_y_context_net`, `I_y_pmf`, `I_y_rangecode`).
      - images P (M, R) : `encode_gaussian` (l. 201-231) : pmf et range coder entrelacés par blocs.
    L'énergie n'est donc attribuée qu'au BLOC entier (composant `y_entropy_block`) ; modélisation probabiliste et codage
    entropique ont des temps distincts mais PAS d'énergie distincte.
  * Le calcul des bits estimés (diagnostic) est inclus dans `*_y_quantize` (l. 215) et dans la boucle de `encode_context_gmm`
    (l. 310-311) ; il ne peut pas être retiré sans modifier le codec : il est inclus et documenté.
  * Pour z (hyper-latent), `*_z_quantize`, `*_z_pmf`, `*_z_rangecode` sont trois stages distincts (entropy_codec.py l. 141, 146, 150).
"""
from __future__ import annotations

from typing import List, Optional

import v6_energy_v61 as E
from v6_profiling import (BlockSpec, CodecMapping, ComponentSpec, FrameEnergy, GroupSpec, component_rows)

BC = "base_codec.py"
EC = "entropy_codec.py"


_PREF = f"{BC}: _enc_hp l.140-148 / _enc_tp l.153-170"
_REFS = {"I": {"analysis": f"{BC}: encode_frame l.214", "hyper_analysis": f"{BC}: encode_frame l.216",
               "cond_net": f"{BC}: encode_frame l.219", "synthesis": f"{BC}: encode_frame l.222",
               "y_quantize": f"{EC}: encode_context_gmm l.291"},
         "P": {"analysis": _PREF, "hyper_analysis": _PREF, "cond_net": _PREF, "synthesis": _PREF,
               "y_quantize": f"{EC}: encode_gaussian l.205"}}


def _branch_specs(tag: str) -> dict:
    """Stages communs aux branches I, M (mouvement), R (résiduel) de l'ENCODEUR."""
    lib = {"I": "image intra", "M": "mouvement", "R": "résiduel (codage conditionnel)"}[tag]
    r = _REFS["I" if tag == "I" else "P"]
    return {
        f"{tag}_analysis": ComponentSpec("analysis", tag, "encoding", f"transformée d'analyse ({lib})", r["analysis"]),
        f"{tag}_hyper_analysis": ComponentSpec("hyper_analysis", tag, "encoding", f"hyper-analyse ({lib})", r["hyper_analysis"]),
        f"{tag}_z_quantize": ComponentSpec("z_quantize", tag, "encoding", "quantification de l'hyper-latent z",
                                           f"{EC}: encode_factorized l.141"),
        f"{tag}_z_pmf": ComponentSpec("z_probability_model", tag, "encoding",
                                      "modélisation probabiliste de z (pmf du prior factorisé)", f"{EC}: encode_factorized l.146"),
        f"{tag}_z_rangecode": ComponentSpec("z_entropy_coding", tag, "encoding", "codage entropique de z (range coder)",
                                            f"{EC}: encode_factorized l.150"),
        f"{tag}_cond_net": ComponentSpec("hyper_synthesis", tag, "encoding",
                                         "hyper-synthèse / réseau de conditionnement (paramètres de probabilité de y)",
                                         r["cond_net"]),
        f"{tag}_y_quantize": ComponentSpec("y_quantize", tag, "encoding",
                                           "quantification de y (inclut le calcul de bits estimés diagnostiques)", r["y_quantize"]),
        f"{tag}_synthesis": ComponentSpec("local_reconstruction", tag, "encoding",
                                          "reconstruction locale de l'encodeur (référence de l'image suivante)", r["synthesis"]),
    }


def _groups(tag: str) -> List[GroupSpec]:
    return [
        GroupSpec("z_coding", tag, ("z_quantize", "z_probability_model", "z_entropy_coding"),
                  "quantification + modélisation + codage entropique de z"),
        GroupSpec("hyper_prior_path", tag, ("hyper_analysis", "z_quantize", "z_probability_model", "z_entropy_coding",
                                           "hyper_synthesis"), "chemin de l'hyper-prior (de l'hyper-analyse à l'hyper-synthèse)"),
        GroupSpec("y_coding", tag, ("y_quantize", "y_entropy_block"), "quantification + bloc entropique de y"),
        GroupSpec("analysis_to_bitstream", tag, ("analysis", "hyper_analysis", "z_quantize", "z_probability_model",
                                                 "z_entropy_coding", "hyper_synthesis", "y_quantize", "y_entropy_block"),
                  "de l'analyse à l'émission complète du flux (hors reconstruction locale)"),
    ]


def build_encoder_mapping() -> CodecMapping:
    stages = {}
    stages["align"] = ComponentSpec("align", "-", "preprocessing", "alignement (padding) de l'image, DANS le codec",
                                    f"{BC}: encode_frame l.211 (I) / l.231 (P) -> self.align.align")
    stages["crop_clamp"] = ComponentSpec("crop_clamp", "-", "postprocessing", "rognage et saturation de la reconstruction locale",
                                         f"{BC}: encode_frame l.226 (I) / l.247 (P)")
    stages["motion_estimation"] = ComponentSpec("motion_estimation", "-", "encoding", "estimation du mouvement (réseau de flot)",
                                                f"{BC}: encode_frame l.236 (encodeur seulement)")
    stages["motion_prediction"] = ComponentSpec("motion_prediction", "-", "encoding",
                                                "prédiction du mouvement (à partir de la 2e image P d'un GOP)",
                                                f"{BC}: encode_frame l.239")
    stages["motion_compensation"] = ComponentSpec("motion_compensation", "-", "encoding",
                                                  "compensation de mouvement (rééchantillonnage + réseau MC)",
                                                  f"{BC}: _motion_compensation l.197-203")
    for tag in ("I", "M", "R"):
        stages.update(_branch_specs(tag))
    blocks = [
        BlockSpec("y_entropy_block", "I", "encoding",
                  "boucle entrelacée par position : réseau de contexte + pmf + range coder (+ bits estimés, tampons)",
                  f"{EC}: encode_context_gmm l.285-322 (boucle l.303-311, accumulateurs l.314-316)",
                  (("context_net", "I_y_context_net"), ("probability_pmf", "I_y_pmf"), ("entropy_coding", "I_y_rangecode"))),
    ]
    for tag in ("M", "R"):
        blocks.append(BlockSpec("y_entropy_block", tag, "encoding",
                                "boucle entrelacée par blocs : pmf + range coder de y (+ bits estimés)",
                                f"{EC}: encode_gaussian l.201-231 (boucle l.217-222, accumulateurs l.225-226)",
                                (("probability_pmf", f"{tag}_y_pmf"), ("entropy_coding", f"{tag}_y_rangecode"))))
    groups: List[GroupSpec] = []
    for tag in ("I", "M", "R"):
        groups += _groups(tag)
    return CodecMapping("enc", stages, blocks, groups)


ENCODER_MAPPING = build_encoder_mapping()


def encoder_rows(fe: FrameEnergy, *, baseline: Optional[E.IdleBaseline] = None,
                 resolution: Optional[E.ResolutionModel] = None, ram: Optional[E.RamModel] = None,
                 validation_status: str = E.VALIDATION_DEFAULT, extra: Optional[dict] = None) -> List[dict]:
    """Lignes de résultats d'UNE image encodée (composants, blocs, sous-opérations en temps seul, intervalles non attribués,
    groupes contigus, image entière). `fe.direction` doit être 'enc'."""
    if fe.direction != "enc":
        raise ValueError(f"encoder_rows attend direction='enc', reçu {fe.direction!r}")
    return component_rows(fe, ENCODER_MAPPING, baseline=baseline, resolution=resolution, ram=ram,
                          validation_status=validation_status, extra=extra)
