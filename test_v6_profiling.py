# -*- coding: utf-8 -*-
"""
Tests de v6_profiling.py (V6Profiler). NIVEAU : LOGICIEL / SIMULÃ‰. Utilise le VRAI `profiling.Profiler` du projet et un codec
SIMULÃ‰ reproduisant la structure d'appels du codec rÃ©el, avec une puissance simulÃ©e connue. Aucune valeur n'est une mesure.
Lancer :  python -m unittest test_v6_profiling -v     (profiling.py du projet doit Ãªtre dans le dossier)
"""
import time
import unittest

from profiling import Profiler

import v6_energy as E
from v6_profiling import V6Profiler
from v6_simulation import SimulatedCodec, make_reader


def run_gop(codec_enc, codec_dec, prof_enc, prof_dec, n=3, gop=4):
    for i in range(n):
        with prof_enc.frame(i, "I" if i % gop == 0 else "P", "enc"):
            codec_enc.encode_frame(i, gop, prof_enc)
    for i in range(n):
        with prof_dec.frame(i, "I" if i % gop == 0 else "P", "dec"):
            codec_dec.decode_frame(i, gop, prof_dec)


class TestPassthrough(unittest.TestCase):
    def test_base_profiler_records_unchanged(self):
        """L'instrumentation ne change ni les noms, ni l'ordre, ni les phases des enregistrements du Profiler de base."""
        be1, _ = make_reader()
        be2, rd2 = make_reader()
        base = Profiler()
        v6 = V6Profiler(rd2)
        c1, c2 = SimulatedCodec("enc", be1, 0.005, 0.02), SimulatedCodec("enc", be2, 0.005, 0.02)
        for prof, codec in ((base, c1), (v6, c2)):
            for i in range(3):
                with prof.frame(i, "I" if i == 0 else "P", "enc"):
                    codec.encode_frame(i, 4, prof)
        key = lambda r: (r["phase"], r["dir"], r["frame"], r["stage"])
        self.assertEqual([key(r) for r in base.records], [key(r) for r in v6.records])
        self.assertEqual([(f["frame"], f["type"], f["dir"], f["phase"]) for f in base.frames],
                         [(f["frame"], f["type"], f["dir"], f["phase"]) for f in v6.frames])

    def test_stage_outside_frame_not_instrumented(self):
        be, rd = make_reader()
        prof = V6Profiler(rd)
        n0 = rd.n_snapshots
        with prof.stage("outside"):
            time.sleep(0.001)
        self.assertEqual(rd.n_snapshots, n0)
        self.assertEqual(prof.energy_frames, [])


class TestPartition(unittest.TestCase):
    def setUp(self):
        self.be, self.rd = make_reader()
        self.prof = V6Profiler(self.rd)
        self.enc = SimulatedCodec("enc", self.be, 0.01, 0.04)
        with self.prof.frame(0, "I", "enc"):
            self.enc.encode_frame(0, 4, self.prof)
        self.fe = self.prof.energy_frames[0]

    def test_exact_partition(self):
        chk = self.fe.check()
        self.assertTrue(chk["exact"], chk)
        self.assertEqual(chk["error_pwh"], 0)
        self.assertEqual(chk["error_hns"], 0)
        self.assertEqual(sum(s.delta.d_pwh for s in self.fe.segments), self.fe.total.d_pwh)

    def test_snapshot_and_segment_counts(self):
        stages = [s for s in self.fe.segments if s.kind == "stage"]
        self.assertEqual(len(self.fe.snapshots), 2 + 2 * len(stages))
        self.assertEqual(len(self.fe.segments), 2 * len(stages) + 1)            # n stages + (n+1) intervalles

    def test_virtual_adds_do_not_create_snapshots_and_sit_in_the_right_gap(self):
        gaps = [s for s in self.fe.segments if s.kind == "gap" and s.virtual_adds]
        self.assertEqual(len(gaps), 1)
        g = gaps[0]
        self.assertEqual(g.prev_stage, "I_y_quantize")
        self.assertEqual(g.next_stage, "I_synthesis")
        self.assertEqual({n for n, _ in g.virtual_adds}, {"I_y_context_net", "I_y_pmf", "I_y_rangecode"})

    def test_stage_time_matches_base_profiler_records(self):
        recs = [r for r in self.prof.records if r["stage"] not in ("I_y_context_net", "I_y_pmf", "I_y_rangecode")]
        segs = [s for s in self.fe.segments if s.kind == "stage"]
        self.assertEqual([r["stage"] for r in recs], [s.name for s in segs])
        for r, s in zip(recs, segs):
            self.assertAlmostEqual(r["seconds"], s.time_profiler_s, places=9)

    
    def test_energy_matches_simulated_ground_truth(self):
        """Compare l'Ã©nergie mesurÃ©e Ã  l'intÃ©grale de la puissance simulÃ©e."""

        truth = {t[0]: t[1] for t in self.enc.truth if t[0] != "loop"}

        for s in self.fe.segments:
            if s.kind != "stage":
                continue

            exp = truth[s.name] * s.delta.dt_emi_s

            self.assertAlmostEqual(
                s.delta.e_pkg_j,
                exp,
                delta=0.08 * exp + 0.004,
                msg=s.name
            )

        loop = [
            s for s in self.fe.segments
            if s.kind == "gap" and s.virtual_adds
        ][0]

        snapshots = {snap.index: snap for snap in self.fe.snapshots}
        snap_start = snapshots[loop.delta.i0]
        snap_end = snapshots[loop.delta.i1]

        pkg = self.rd.pkg_channel

        t0 = snap_start.counters[pkg][1] * E.HNS_TO_S
        t1 = snap_end.counters[pkg][1] * E.HNS_TO_S

        expected_j = 0.0
        history = self.be._hist

        for i, (ti, _, power) in enumerate(history):
            if i + 1 < len(history):
                tj = history[i + 1][0]
            else:
                tj = t1

            overlap_start = max(t0, ti)
            overlap_end = min(t1, tj)

            if overlap_end > overlap_start:
                expected_j += power * (overlap_end - overlap_start)

        self.assertAlmostEqual(
            loop.delta.e_pkg_j,
            expected_j,
            delta=0.08 * expected_j + 0.004,
            msg="gap contenant les opÃ©rations virtuelles"
        )

class TestEdgeCases(unittest.TestCase):
    def setUp(self):
        self.be, self.rd = make_reader()
        self.prof = V6Profiler(self.rd)

    def test_nested_stage_is_time_only(self):
        with self.prof.frame(0, "I", "enc"):
            with self.prof.stage("outer"):
                with self.prof.stage("inner"):
                    time.sleep(0.005)
        fe = self.prof.energy_frames[0]
        stages = [s for s in fe.segments if s.kind == "stage"]
        self.assertEqual([s.name for s in stages], ["outer"])                  # un seul segment : pas de double comptage
        self.assertEqual([n for n, _ in stages[0].nested], ["inner"])
        self.assertEqual({r["stage"] for r in self.prof.records}, {"outer", "inner"})   # le temps des deux est conservÃ©
        self.assertTrue(fe.check()["exact"])

    def test_phase_and_context(self):
        self.prof.context = {"repetition": 3, "checkpoint": "base_1"}
        with self.prof.phase("warmup"):
            with self.prof.frame(0, "I", "enc"):
                with self.prof.stage("a"):
                    time.sleep(0.002)
        with self.prof.frame(1, "P", "enc"):
            with self.prof.stage("a"):
                time.sleep(0.002)
        f0, f1 = self.prof.energy_frames
        self.assertEqual((f0.phase, f1.phase), ("warmup", "measured"))
        self.assertEqual(f0.context["repetition"], 3)
        self.assertEqual(f1.context["checkpoint"], "base_1")

    def test_exception_inside_stage_keeps_partition_exact(self):
        with self.assertRaises(RuntimeError):
            with self.prof.frame(0, "I", "enc"):
                with self.prof.stage("boom"):
                    raise RuntimeError("x")
        fe = self.prof.energy_frames[0]
        self.assertTrue(fe.check()["exact"])
        self.assertEqual([s.name for s in fe.segments if s.kind == "stage"], ["boom"])

    def test_empty_frame_has_one_gap(self):
        with self.prof.frame(0, "I", "enc"):
            pass
        fe = self.prof.energy_frames[0]
        self.assertEqual(len(fe.segments), 1)
        self.assertEqual(fe.segments[0].kind, "gap")
        self.assertTrue(fe.check()["exact"])

    def test_p_frame_structure_follows_p_order(self):
        enc = SimulatedCodec("enc", self.be, 0.003, 0.01)
        for i in range(3):
            with self.prof.frame(i, "I" if i == 0 else "P", "enc"):
                enc.encode_frame(i, 8, self.prof)
        names = [[s.name for s in fe.segments if s.kind == "stage"] for fe in self.prof.energy_frames]
        self.assertNotIn("motion_prediction", names[1])        # 1re image P du GOP : p_order = 1
        self.assertIn("motion_prediction", names[2])          # 2e image P : p_order = 2
        self.assertIn("motion_estimation", names[1])
        self.assertNotIn("motion_estimation", names[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
