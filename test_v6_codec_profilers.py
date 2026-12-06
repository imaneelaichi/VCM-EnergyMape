# -*- coding: utf-8 -*-
"""
Tests de v6_encoder_profiler.py et v6_decoder_profiler.py. NIVEAU : LOGICIEL / SIMULÉ (codec SIMULÉ, compteur SIMULÉ).
Vérifient la classification en composants, la politique d'énergie (jamais d'énergie attribuée aux sous-opérations
entrelacées), les intervalles non attribués, les groupes contigus, les nets négatifs conservés et l'absence de double comptage.
Lancer :  python -m unittest test_v6_codec_profilers -v
"""
import json
import math
import unittest

import v6_energy as E
from v6_decoder_profiler import DECODER_MAPPING, decoder_rows
from v6_encoder_profiler import ENCODER_MAPPING, encoder_rows
from v6_profiling import V6Profiler
from v6_simulation import SimulatedCodec, make_reader


def make_frames(mode="enc", n=3, gop=8, stage_s=0.01, loop_s=0.04, extra_stage=None):
    be, rd = make_reader()
    prof = V6Profiler(rd)
    codec = SimulatedCodec(mode, be, stage_s, loop_s, extra_stage=extra_stage)
    for i in range(n):
        with prof.frame(i, "I" if i % gop == 0 else "P", mode):
            (codec.encode_frame if mode == "enc" else codec.decode_frame)(i, gop, prof)
    return prof, codec


def comps(rows, kinds=("stage", "io", "block")):
    return {(r["branch"], r["component"]) for r in rows if r["row_kind"] in kinds}


def ch_manual(period=0.0005, step=20.0, lat95=0.0005, s0=1e-4):
    return E.CounterCharacterization("t", {}, True, {"p95_s": lat95, "median_s": lat95},
                                     {"energy_update_period_s": period, "timestamp_update_period_s": period,
                                      "min_positive_step_pwh": step}, [{"condition": "idle", "fit": {"s0_j": s0, "s1_w": 0.0}}])


class TestEncoderRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prof, cls.codec = make_frames("enc", 3, 8)
        cls.rows = [encoder_rows(fe) for fe in cls.prof.energy_frames]

    def test_I_components(self):
        c = comps(self.rows[0])
        expected = {("-", "align"), ("I", "analysis"), ("I", "hyper_analysis"), ("I", "z_quantize"),
                    ("I", "z_probability_model"), ("I", "z_entropy_coding"), ("I", "hyper_synthesis"), ("I", "y_quantize"),
                    ("I", "y_entropy_block"), ("I", "local_reconstruction"), ("-", "crop_clamp")}
        self.assertEqual(c, expected)
        self.assertFalse([r for r in self.rows[0] if str(r["component"]).startswith("UNMAPPED")])

    def test_block_subtimes_have_time_but_no_energy(self):
        rows = self.rows[0]
        block = [r for r in rows if r["row_kind"] == "block"][0]
        sub = json.loads(block["subtimes_json"])
        self.assertEqual(set(sub), {"context_net", "probability_pmf", "entropy_coding"})
        self.assertAlmostEqual(sum(sub.values()), 0.04 * 0.9, places=6)
        self.assertGreaterEqual(block["unattributed_s"], 0.0)
        self.assertAlmostEqual(
            sum(sub.values()) + block["unattributed_s"],
            block["time_perf_s"],
            places=9
        )
        self.assertTrue(math.isfinite(block["energy_cpu_pkg_gross_j"]))          # l'énergie existe pour le BLOC entier
        subs = [r for r in rows if r["row_kind"] == "subop_time_only"]
        self.assertEqual({r["component"] for r in subs},
                         {"y_entropy_block.context_net", "y_entropy_block.probability_pmf", "y_entropy_block.entropy_coding"})
        for r in subs:                                                            # AUCUNE énergie attribuée aux sous-opérations
            self.assertIsNone(r["energy_cpu_pkg_gross_j"])
            self.assertIsNone(r["energy_cpu_pkg_net_j"])
            self.assertIsNone(r["energy_ram_modelled_j"])
            self.assertEqual(r["energy_resolution_status"], "not_attributed_interleaved")
            self.assertFalse(r["energy_reportable"])
            self.assertGreater(r["time_profiler_s"], 0)

    def test_P_frames_branches_and_p_order(self):
        p1, p2 = comps(self.rows[1]), comps(self.rows[2])
        for c in ((("-", "motion_estimation")), ("-", "motion_compensation"), ("M", "analysis"), ("R", "analysis"),
                  ("M", "y_entropy_block"), ("R", "y_entropy_block"), ("R", "hyper_synthesis")):
            self.assertIn(c, p1)
        self.assertNotIn(("-", "motion_prediction"), p1)       # 1re image P : p_order = 1
        self.assertIn(("-", "motion_prediction"), p2)          # 2e image P : p_order = 2
        self.assertFalse(any(b == "I" for b, _ in p1))
        subs = {r["component"] for r in self.rows[1] if r["row_kind"] == "subop_time_only" and r["branch"] == "M"}
        self.assertEqual(subs, {"y_entropy_block.probability_pmf", "y_entropy_block.entropy_coding"})   # pas de context_net

    def test_no_standalone_residual_computation_component(self):
        names = {c for _, c in comps(self.rows[1])}
        self.assertNotIn("residual_computation", names)
        self.assertNotIn("calcul_du_residu", names)
        self.assertIn(("R", "analysis"), comps(self.rows[1]))  # le résiduel est codé via R_analysis (codage conditionnel)

    def test_direction_guard(self):
        pd, _ = make_frames("dec", 1, 8)
        with self.assertRaises(ValueError):
            encoder_rows(pd.energy_frames[0])
        with self.assertRaises(ValueError):
            decoder_rows(self.prof.energy_frames[0])

    def test_unassigned_intervals_identified_and_no_double_counting(self):
        for rows, fe in zip(self.rows, self.prof.energy_frames):
            tot = [r for r in rows if r["row_kind"] == "frame_total"][0]
            self.assertTrue(tot["partition_exact"])
            self.assertEqual(tot["partition_error_pwh"], 0)
            self.assertEqual(tot["partition_error_hns"], 0)
            self.assertAlmostEqual(tot["assigned_energy_fraction"] + tot["unassigned_energy_fraction"], 1.0, places=12)
            gaps = [r for r in rows if r["row_kind"] == "unassigned_gap_total"][0]
            n_gap_seg = sum(1 for s in fe.segments if s.kind == "gap")
            n_blocks = sum(1 for s in fe.segments if s.kind == "gap" and s.virtual_adds)
            self.assertEqual(gaps["n_intervals"], n_gap_seg - n_blocks)
            # énergie des composants + intervalles non attribués = énergie de l'image (entiers exacts)
            seg_pwh = sum(s.delta.d_pwh for s in fe.segments)
            self.assertEqual(seg_pwh, fe.total.d_pwh)

    def test_groups_are_exact_sums_including_gaps(self):
        fe = self.prof.energy_frames[0]
        rows = self.rows[0]
        g = [r for r in rows if r["row_kind"] == "group" and r["component"] == "z_coding" and r["branch"] == "I"][0]
        members = [s for s in fe.segments if s.kind == "stage" and s.name in ("I_z_quantize", "I_z_pmf", "I_z_rangecode")]
        s0, s1 = min(s.seq for s in members), max(s.seq for s in members)
        exp = sum(fe.segments[i].delta.e_pkg_j for i in range(s0, s1 + 1))
        self.assertAlmostEqual(g["energy_cpu_pkg_gross_j"], exp, places=12)
        self.assertEqual(g["n_gaps_included"], 2)
        gy = [r for r in rows if r["row_kind"] == "group" and r["component"] == "y_coding"][0]
        self.assertEqual(json.loads(gy["members_json"]), ["y_quantize", "y_entropy_block"])

    def test_all_rows_simulated_origin(self):
        for rows in self.rows:
            for r in rows:
                self.assertEqual(r["data_origin"], "simulated")
                self.assertEqual(r["validation_status"], "NOT_VALIDATED")
                self.assertTrue(str(r["energy_class"]).startswith(("simulated_", "not_attributed")), r["energy_class"])

    def test_time_emi_and_perf_preserve_distinct_clock_measurements(self):
        fe = self.prof.energy_frames[0]

        # Correspondance entre le numéro de segment et le segment original.
        segments_by_seq = {s.seq: s for s in fe.segments}

        for r in self.rows[0]:
            if r["row_kind"] != "stage":
                continue

            self.assertIn(r["seq"], segments_by_seq)
            seg = segments_by_seq[r["seq"]]

            # Chaque durée exportée doit correspondre à sa mesure originale.
            self.assertAlmostEqual(
                r["time_emi_s"],
                seg.delta.dt_emi_s,
                places=12
            )

            self.assertAlmostEqual(
                r["time_perf_s"],
                seg.delta.dt_perf_s,
                places=12
            )

            # Les latences des deux lectures doivent être valides.
            self.assertGreaterEqual(seg.delta.latency_a_s, 0.0)
            self.assertGreaterEqual(seg.delta.latency_b_s, 0.0)

class TestDecoderRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prof, _ = make_frames("dec", 3, 8)
        cls.rows = [decoder_rows(fe) for fe in cls.prof.energy_frames]

    def test_I_components(self):
        expected = {("I", "z_probability_model"), ("I", "z_entropy_decoding"), ("I", "z_dequantize"),
                    ("I", "hyper_synthesis"), ("I", "y_entropy_block"), ("I", "synthesis"), ("-", "crop_clamp")}
        self.assertEqual(comps(self.rows[0]), expected)
        subs = {r["component"] for r in self.rows[0] if r["row_kind"] == "subop_time_only"}
        self.assertEqual(subs, {"y_entropy_block.context_net", "y_entropy_block.probability_pmf", "y_entropy_block.entropy_decoding"})

    def test_P_components(self):
        p1, p2 = comps(self.rows[1]), comps(self.rows[2])
        for c in (("-", "align"), ("-", "motion_compensation"), ("M", "y_dequantize"), ("R", "y_dequantize"),
                  ("M", "synthesis"), ("R", "synthesis"), ("M", "y_entropy_block")):
            self.assertIn(c, p1)
        self.assertNotIn(("-", "motion_estimation"), p1 | p2)       # le décodeur n'estime pas le mouvement
        self.assertNotIn(("-", "motion_prediction"), p1)
        self.assertIn(("-", "motion_prediction"), p2)

    def test_dequantize_of_I_context_path_is_inside_block(self):
        self.assertNotIn(("I", "y_dequantize"), comps(self.rows[0]))   # pas de stage dans le chemin contexte (documenté)


class TestPolicyAndNet(unittest.TestCase):
    def test_uncharacterised_means_nothing_is_reportable(self):
        prof, _ = make_frames("enc", 1, 8)
        rows = encoder_rows(prof.energy_frames[0])
        self.assertFalse(any(r["energy_reportable"] for r in rows))
        self.assertTrue(all(r["energy_resolution_status"] in (E.ST_PENDING, "not_attributed_interleaved") for r in rows))

    def test_resolution_follows_declared_tolerance(self):
        prof, _ = make_frames("enc", 1, 8, stage_s=0.01, loop_s=0.04)
        model = E.ResolutionModel(ch_manual(), 0.05)
        rows = encoder_rows(prof.energy_frames[0], resolution=model)
        stages = [r for r in rows if r["row_kind"] == "stage"]
        self.assertTrue(any(r["energy_reportable"] for r in stages))
        for r in rows:
            if r["energy_resolution_status"] in (E.ST_RESOLVED, E.ST_UNRESOLVED) and r["energy_u_rel"] is not None:
                self.assertEqual(r["energy_reportable"], r["energy_u_rel"] <= 0.05)
        # tolérance non déclarée : l'incertitude est calculée mais rien n'est « résolu »
        rows2 = encoder_rows(prof.energy_frames[0], resolution=E.ResolutionModel(ch_manual(), None))
        self.assertTrue(all(not r["energy_reportable"] for r in rows2))
        self.assertTrue(any(r["energy_resolution_status"] == E.ST_TOL_UNSET for r in rows2))

    def test_high_uncertainty_segments_are_unresolved(self):
        prof, _ = make_frames("enc", 1, 8, stage_s=0.0004, loop_s=0.0008)

        # Première passe : calculer l'incertitude sans déclarer de tolérance.
        rows_probe = encoder_rows(
            prof.energy_frames[0],
            resolution=E.ResolutionModel(ch_manual(s0=5e-4), None)
        )

        stages_probe = [
            r for r in rows_probe
            if r["row_kind"] == "stage"
            and r["energy_u_rel"] is not None
            and math.isfinite(r["energy_u_rel"])
        ]

        self.assertGreater(len(stages_probe), 5)

        # La tolérance est choisie à partir de l'incertitude réellement calculée.
        min_u_rel = min(r["energy_u_rel"] for r in stages_probe)
        test_tolerance = min_u_rel / 2.0

        rows = encoder_rows(
            prof.energy_frames[0],
            resolution=E.ResolutionModel(ch_manual(s0=5e-4), test_tolerance)
        )

        stages = [r for r in rows if r["row_kind"] == "stage"]
        self.assertGreater(len(stages), 5)

        for r in stages:
            if r["energy_u_rel"] is not None:
                self.assertGreater(r["energy_u_rel"], test_tolerance)
                self.assertEqual(r["energy_resolution_status"], E.ST_UNRESOLVED)
                self.assertFalse(r["energy_reportable"])
            self.assertIsNotNone(r["energy_cpu_pkg_gross_j"])

    def test_negative_net_kept_and_formula_exact(self):
        prof, _ = make_frames("enc", 1, 8)
        base = E.IdleBaseline([E.IdleWindow(500.0, 10.0, 10.0, 50.0, False)], 10.0, E.ORIGIN_SIM)        # P_repos = 50 W
        rows = encoder_rows(prof.energy_frames[0], baseline=base)
        stage_rows = [r for r in rows if r["row_kind"] == "stage"]
        self.assertTrue(all(r["energy_cpu_pkg_net_j"] < 0 for r in stage_rows))
        for r in stage_rows:
            self.assertAlmostEqual(r["energy_cpu_pkg_net_j"], r["energy_cpu_pkg_gross_j"] - 50.0 * r["time_emi_s"], places=12)
            self.assertAlmostEqual(r["power_cpu_pkg_net_avg_w"], r["energy_cpu_pkg_net_j"] / r["time_emi_s"], places=9)

    def test_ram_is_modelled_and_hybrid_is_labelled(self):
        prof, _ = make_frames("enc", 1, 8)
        rows = encoder_rows(prof.energy_frames[0], ram=E.RamModel(10.0, "test"))
        for r in rows:
            if r["row_kind"] == "subop_time_only":
                self.assertIsNone(r["energy_ram_modelled_j"])
                continue
            self.assertAlmostEqual(r["energy_ram_modelled_j"], 10.0 * r["time_emi_s"], places=9)
            self.assertEqual(r["energy_ram_net_j"], 0.0)
            self.assertEqual(r["ram_net_nature"], E.RAM_NET_NATURE)
            self.assertAlmostEqual(r["energy_total_hybrid_j"], r["energy_cpu_pkg_gross_j"] + r["energy_ram_modelled_j"], places=9)
            self.assertIn("modelled", r["nature_ram"])
            self.assertIn("hybrid", r["nature_hybrid"])

    def test_unmapped_stage_is_reported_not_hidden(self):
        prof, _ = make_frames("enc", 1, 8, extra_stage="mystery_stage")
        rows = encoder_rows(prof.energy_frames[0])
        self.assertTrue(any(r["component"] == "UNMAPPED:mystery_stage" for r in rows))
        tot = [r for r in rows if r["row_kind"] == "frame_total"][0]
        self.assertEqual(tot["n_unmapped"], 1)
        self.assertIn("mystery_stage", tot["unmapped_json"])

    def test_context_and_extra_fields_propagate(self):
        be, rd = make_reader()
        prof = V6Profiler(rd)
        prof.context = {"checkpoint": "base_1", "resolution": "768x432", "gop": 8, "repetition": 2}
        codec = SimulatedCodec("enc", be, 0.005, 0.01)
        with prof.frame(0, "I", "enc"):
            codec.encode_frame(0, 8, prof)
        rows = encoder_rows(prof.energy_frames[0], extra={"run_id": "R1"})
        for r in rows:
            self.assertEqual((r["checkpoint"], r["resolution"], r["gop"], r["repetition"], r["run_id"]),
                             ("base_1", "768x432", 8, 2, "R1"))
            self.assertEqual((r["frame_type"], r["direction"], r["phase"]), ("I", "enc", "measured"))


class TestMappingTables(unittest.TestCase):
    def test_every_component_has_a_code_reference(self):
        for m in (ENCODER_MAPPING, DECODER_MAPPING):
            for name, s in m.stages.items():
                self.assertTrue(s.code_ref and (".py" in s.code_ref), name)
                self.assertIn(s.pipeline_stage, ("preprocessing", "encoding", "decoding", "postprocessing", "bitstream_io"))
            for b in m.blocks:
                self.assertTrue(b.code_ref and b.subops)

    def test_group_members_exist_in_the_mapping(self):
        for m in (ENCODER_MAPPING, DECODER_MAPPING):
            by_branch = {}
            for s in m.stages.values():
                by_branch.setdefault(s.branch, set()).add(s.component)
            for b in m.blocks:
                by_branch.setdefault(b.branch, set()).add(b.component)
            for g in m.groups:
                for mem in g.members:
                    self.assertIn(mem, by_branch[g.branch], f"{m.direction}/{g.name}/{mem}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
