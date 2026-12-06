# -*- coding: utf-8 -*-
"""
Tests unitaires de v6_energy.py. NIVEAU : LOGICIEL / SIMULÉ. Aucun matériel, aucun codec, aucune expérience.
Le backend `SimulatedBackend` intègre une puissance CONNUE : ces tests vérifient la LOGIQUE de calcul, pas le compteur réel.
Lancer :  python -m unittest test_v6_energy -v
"""
import math
import os
import sys
import tempfile
import unittest

import v6_energy as E
from v6_simulation import make_reader


def snap(i, pwh, hns, t=0.0, lat=0.0, extra=None):
    c = {E.PKG_CHANNEL: (pwh, hns)}
    c.update(extra or {})
    return E.Snapshot(i, t - lat / 2, t + lat / 2, c)


class TestUnits(unittest.TestCase):
    def test_conversions(self):
        self.assertAlmostEqual(E.PWH_TO_J, 3.6e-9)
        a, b = snap(0, 0, 0, 0.0), snap(1, 1_000_000_000, 10_000_000, 1.0)       # 1e9 pWh = 3.6 J ; 1e7 x 100 ns = 1 s
        d = E.delta(a, b)
        self.assertAlmostEqual(d.e_pkg_j, 3.6)
        self.assertAlmostEqual(d.dt_emi_s, 1.0)
        self.assertAlmostEqual(d.p_avg_w, 3.6)
        self.assertEqual(d.flags, ())

    def test_flags_and_nan(self):
        d = E.delta(snap(0, 100, 10), snap(1, 50, 20))
        self.assertIn("counter_decreased", d.flags)
        self.assertTrue(math.isnan(d.e_pkg_j) and math.isnan(d.p_avg_w))
        d2 = E.delta(snap(0, 100, 10), snap(1, 200, 10))
        self.assertIn("timestamp_not_advancing", d2.flags)
        self.assertTrue(math.isnan(d2.p_avg_w))
        self.assertFalse(d2.ok)
        self.assertTrue(math.isnan(d2.e_pkg_j))

    def test_diagnostic_channels_kept_apart(self):
        a = snap(0, 0, 0, extra={"RAPL_Package0_PP0": (0, 0), "RAPL_Package0_DRAM": (0, 0)})
        b = snap(1, 1000, 10, extra={"RAPL_Package0_PP0": (600, 10), "RAPL_Package0_DRAM": (150, 10)})
        d = E.delta(a, b)
        self.assertEqual(d.d_pwh, 1000)
        self.assertEqual(d.diag_d_pwh, {"RAPL_Package0_PP0": 600, "RAPL_Package0_DRAM": 150})
        self.assertAlmostEqual(d.diag_j()["RAPL_Package0_PP0"], 600 * 3.6e-9)

    def test_merge_preserves_invalid_timestamp(self):
        # Premier segment : valide
        d1 = E.delta(
            snap(0, 100, 10),
            snap(1, 200, 20)
        )

        # Deuxième segment : énergie positive, mais temps nul
        d2 = E.delta(
            snap(1, 200, 20),
            snap(2, 300, 20)
        )

        self.assertTrue(d1.ok)
        self.assertFalse(d2.ok)

        # Fusion des deux segments
        merged = E.merge_deltas([d1, d2])

        self.assertIn("timestamp_not_advancing", merged.flags)
        self.assertFalse(merged.ok)
        self.assertTrue(math.isnan(merged.e_pkg_j))


class TestPartition(unittest.TestCase):
    def test_exact_partition_and_merge(self):
        import random
        rng = random.Random(1)
        pwh = hns = 0
        snaps = [snap(0, 0, 0)]
        for i in range(1, 30):
            pwh += rng.randint(0, 10 ** 7)
            hns += rng.randint(1, 10 ** 6)
            snaps.append(snap(i, pwh, hns, t=i * 0.01))
        parts = [E.delta(snaps[i], snaps[i + 1]) for i in range(29)]
        total = E.delta(snaps[0], snaps[-1])
        v = E.verify_partition(total, parts)
        self.assertTrue(v["exact"], v)
        self.assertEqual(v["error_pwh"], 0)
        m = E.merge_deltas(parts[3:9])
        self.assertEqual(m.d_pwh, sum(p.d_pwh for p in parts[3:9]))
        self.assertEqual((m.i0, m.i1), (3, 9))
        with self.assertRaises(ValueError):
            E.merge_deltas([parts[0], parts[2]])                      # non contigus : refusé
        self.assertFalse(E.verify_partition(total, parts[:-1])["exact"])        # un segment manquant est détecté


class TestSimulatedBackend(unittest.TestCase):
    def test_constant_power_energy(self):
        be, rd = make_reader(power_w=10.0, update_period_s=0.0005, quantum_pwh=10.0, latency_s=0.0)
        be.set_power(10.0)
        a = rd.snapshot()
        import time
        time.sleep(0.3)
        b = rd.snapshot()
        d = E.delta(a, b)
        self.assertAlmostEqual(d.e_pkg_j / d.dt_emi_s, 10.0, delta=0.05)
        self.assertGreater(d.dt_emi_s, 0.29)
        self.assertEqual(rd.origin, E.ORIGIN_SIM)

    def test_granularity_and_quantum(self):
        be, rd = make_reader(power_w=5.0, update_period_s=0.02, quantum_pwh=1e6, latency_s=0.0)
        a = rd.snapshot()
        b = rd.snapshot()
        self.assertEqual(a.counters[E.PKG_CHANNEL][1] // 1, a.counters[E.PKG_CHANNEL][1])
        for _ in range(5):
            s = rd.snapshot()
            self.assertEqual(s.counters[E.PKG_CHANNEL][0] % 1_000_000, 0)

    def test_monotone_without_noise(self):
        be, rd = make_reader(power_w=3.0)
        vals = [rd.snapshot().counters[E.PKG_CHANNEL][0] for _ in range(50)]
        self.assertEqual(vals, sorted(vals))


class TestCharacterisation(unittest.TestCase):
    def test_read_latency(self):
        be, rd = make_reader(latency_s=0.003)
        r = E.measure_read_latency(rd, n=30, warmup=3)
        self.assertGreaterEqual(r["median_s"], 0.003)
        self.assertLess(r["median_s"], 0.05)
        self.assertGreaterEqual(r["p95_s"], r["median_s"])

    def test_granularity_detection(self):
        be, rd = make_reader(power_w=5.0, update_period_s=0.02, quantum_pwh=1e6, latency_s=0.0)
        g = E.measure_granularity(rd, duration_s=1.0)
        self.assertAlmostEqual(g["timestamp_update_period_s"], 0.02, delta=0.004)
        self.assertGreater(g["stale_read_fraction"], 0.5)                   # lectures plus rapides que les mises à jour
        self.assertEqual(g["min_positive_step_pwh"] % 1_000_000, 0)
        self.assertLessEqual(g["min_positive_step_pwh"], 5.0 * 0.04 / 3.6e-9)
        self.assertEqual(g["n_negative_steps"], 0)

    def test_noise_fit(self):
        """Bruit de lecture simulé connu (sigma par instantané) : l'écart-type de ΔE doit valoir ≈ sqrt(2) x sigma.
        Estimation POOLÉE sur toutes les durées (n = 10 répétitions x 3 durées) : un écart-type isolé à 6 répétitions a ~30 %
        d'erreur relative, ce qui rendait la version précédente de ce test intermittente (défaut du test, pas du module)."""
        be, rd = make_reader(power_w=2.0, update_period_s=0.0005, quantum_pwh=20.0, noise_pwh=2e5, seed=3)
        n = E.measure_noise(rd, [0.05, 0.1, 0.15], reps=10)
        sigma_read_j = 2e5 * 3.6e-9                                         # bruit de lecture par instantané
        expected = sigma_read_j * math.sqrt(2)                              # écart-type de ΔE (deux lectures)
        pooled = math.sqrt(sum(r["std_e_j"] ** 2 for r in n["per_duration"]) / len(n["per_duration"]))
        self.assertEqual(len(n["per_duration"]), 3)
        self.assertGreater(pooled, 0.5 * expected)
        self.assertLess(pooled, 2.5 * expected)             # marge : la péremption simulée (0,5 ms) ajoute un peu de variance
        self.assertIsNotNone(n["fit"]["s0_j"])
        self.assertGreater(n["fit"]["s0_j"], 0.0)

    def test_noise_estimate_ignores_sleep_duration_jitter(self):
        """Régression : la gigue de durée de sleep() (±plusieurs ms, ~15 ms sous Windows) ne doit pas être comptée comme bruit
        de mesure, car la durée d'un segment est mesurée par l'horloge du compteur."""
        import random
        import time as _t
        rng = random.Random(5)

        def jittery_sleep(T):
            _t.sleep(T + rng.uniform(0.0, 0.006))                  # gigue simulée jusqu'à 6 ms
        be, rd = make_reader(power_w=5.0, update_period_s=0.0005, quantum_pwh=20.0, noise_pwh=1e4, seed=1)
        n = E.measure_noise(rd, [0.04, 0.06, 0.08], reps=10, sleep=jittery_sleep)
        for row in n["per_duration"]:
            self.assertGreater(row["std_dt_s"], 0.0008)                       # la gigue de durée est bien présente
            self.assertGreater(row["std_e_raw_j"], 5 * row["std_e_j"])       # E brute contaminée, résidu non
            self.assertLess(row["std_e_j"], 0.002)                           # résidu ≈ bruit de lecture (3,6e-5 J) + marge

    def test_characterise_roundtrip_and_cli(self):
        be, rd = make_reader(power_w=3.0, update_period_s=0.002, latency_s=0.0005, noise_pwh=1e5)
        ch = E.characterise(rd, latency_n=20, granularity_s=0.3, noise_durations_s=(0.05, 0.1), noise_reps=3)
        self.assertTrue(ch.is_simulated)
        self.assertTrue(any("SIMULATION" in n for n in ch.notes))
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "c.json")
            ch.save(p)
            ch2 = E.CounterCharacterization.load(p)
            self.assertEqual(ch2.read_latency, ch.read_latency)
            self.assertTrue(ch2.is_simulated)
            out = os.path.join(td, "o")
            rc = E.main(["diagnose", "--backend", "sim", "--out", out, "--latency-n", "10", "--granularity-s", "0.2",
                         "--noise-durations", "0.05,0.1", "--noise-reps", "3"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(out, "counter_characterisation.json")))
            rc2 = E.main(["diagnose", "--backend", "sim", "--out", out])        # dossier non vide : refus, aucun écrasement
            self.assertEqual(rc2, 2)

    @unittest.skipIf(sys.platform.startswith("win"), "vérifie le refus hors Windows")
    def test_windows_backend_refused_off_windows(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(E.main(["diagnose", "--backend", "windows", "--out", os.path.join(td, "x")]), 3)


def manual_ch(period=0.01, step_pwh=1e6, lat95=0.001, s0=0.001, s1=0.0):
    return E.CounterCharacterization(
        "t", {}, True, {"p95_s": lat95, "median_s": lat95}, {"energy_update_period_s": period, "timestamp_update_period_s": period,
                                                              "min_positive_step_pwh": step_pwh},
        [{"condition": "idle", "fit": {"s0_j": s0, "s1_w": s1}}])


class TestResolution(unittest.TestCase):
    def test_statuses(self):
        long_ = E.delta(snap(0, 0, 0), snap(1, int(10.0 / 3.6e-9), 20_000_000))          # 10 J sur 2 s
        short = E.delta(snap(0, 0, 0), snap(1, int(0.01 / 3.6e-9), 20_000))              # 0,01 J sur 2 ms
        self.assertEqual(E.ResolutionModel(None).assess(long_)["status"], E.ST_PENDING)              # non caractérisé
        r = E.ResolutionModel(manual_ch(), None).assess(long_)
        self.assertEqual(r["status"], E.ST_TOL_UNSET)                                                # tolérance non déclarée
        self.assertIsNotNone(r["u_rel"])
        m = E.ResolutionModel(manual_ch(), 0.05)
        self.assertEqual(m.assess(long_)["status"], E.ST_RESOLVED)
        self.assertEqual(m.assess(short)["status"], E.ST_UNRESOLVED)
        bad = E.delta(snap(0, 100, 0), snap(1, 10, 10))
        self.assertEqual(m.assess(bad)["status"], E.ST_INVALID)

    def test_inadequate_characterisation_never_resolves(self):
        long_ = E.delta(snap(0, 0, 0), snap(1, int(10.0 / 3.6e-9), 20_000_000))
        good = manual_ch()
        self.assertTrue(good.adequacy()["ok"])
        bad_mono = manual_ch()
        bad_mono.granularity["n_negative_steps"] = 12                              # compteur non monotone observé
        bad_period = manual_ch()
        bad_period.granularity["energy_update_period_s"] = float("nan")
        bad_period.granularity["timestamp_update_period_s"] = float("nan")
        no_noise = manual_ch()
        no_noise.noise = [{"condition": "idle", "fit": {"s0_j": None, "s1_w": None}}]
        for name, ch in (("non monotone", bad_mono), ("période", bad_period), ("bruit", no_noise)):
            self.assertFalse(ch.adequacy()["ok"], name)
            self.assertTrue(ch.adequacy()["reasons"], name)
            r = E.ResolutionModel(ch, 0.5).assess(long_)               # même avec une tolérance très large
            self.assertEqual(r["status"], E.ST_PENDING, name)
            self.assertNotEqual(E.describe_energy(long_, origin=E.ORIGIN_HW, resolution=E.ResolutionModel(ch, 0.5))
                                ["energy_resolution_status"], E.ST_RESOLVED, name)

    def test_noisy_simulated_counter_is_flagged_inadequate(self):
        """Un compteur simulé non monotone doit produire une caractérisation inadéquate et une alerte explicite."""
        be, rd = make_reader(power_w=4.0, update_period_s=0.005, quantum_pwh=2000.0, noise_pwh=10_000_000.0, seed=1)        
        ch = E.characterise(rd, latency_n=10, granularity_s=0.3, noise_durations_s=(0.05, 0.1), noise_reps=3)
        self.assertGreater(ch.granularity["n_negative_steps"], 0)
        self.assertFalse(ch.adequacy()["ok"])
        self.assertTrue(any("ALERTE" in n for n in ch.notes))
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "c.json")
            ch.save(p)
            import json as _j
            with open(p, encoding="utf-8") as fh:
                saved = _j.load(fh)
            self.assertFalse(saved["adequacy"]["ok"])                              # écrit dans le fichier
            self.assertFalse(E.CounterCharacterization.load(p).adequacy()["ok"])    # et recalculé au chargement

    def test_uncertainty_formula(self):
        m = E.ResolutionModel(manual_ch(period=0.01, step_pwh=1e6, lat95=0.001, s0=0.001), 0.05)
        u = m.uncertainty_j(10.0, 2.0)                                # P = 5 W
        exp = math.sqrt((1e6 * 3.6e-9 / math.sqrt(6)) ** 2 + (5 * 0.01 / math.sqrt(6)) ** 2 + (5 * 0.001 / math.sqrt(6)) ** 2 + 0.001 ** 2)
        self.assertAlmostEqual(u, exp, places=9)


class TestBaselineAndNet(unittest.TestCase):
    def test_idle_baseline_discards_warmup(self):
        be, rd = make_reader(power_w=2.0, update_period_s=0.0005)
        b = E.measure_idle(rd, window_s=0.1, n_windows=3, warmup_windows=1)
        self.assertEqual(len(b.windows), 4)
        self.assertTrue(b.windows[0].discarded and not any(w.discarded for w in b.windows[1:]))
        self.assertEqual(b.n, 3)
        self.assertAlmostEqual(b.p_idle_w, 2.0, delta=0.1)
        self.assertEqual(len(b.to_rows()), 4)                         # toutes les fenêtres sont conservées

    def test_net_negative_is_kept(self):
        self.assertEqual(E.net_energy_j(1.0, 1.0, 2.0), -1.0)        # ni zéro, ni valeur absolue
        be, rd = make_reader(power_w=2.0)
        base = E.IdleBaseline([E.IdleWindow(100.0, 10.0, 10.0, 10.0, False)], 10.0, E.ORIGIN_SIM)   # P_repos = 10 W
        d = E.delta(snap(0, 0, 0), snap(1, int(5.0 / 3.6e-9), 10_000_000))                           # 5 J sur 1 s = 5 W
        row = E.describe_energy(d, origin=E.ORIGIN_SIM, baseline=base)
        self.assertAlmostEqual(row["energy_cpu_pkg_net_j"], -5.0, places=6)
        self.assertLess(row["power_cpu_pkg_net_avg_w"], 0)
        self.assertEqual(row["net_status"], "computed")


class TestDescribe(unittest.TestCase):
    def setUp(self):
        a = snap(0, 0, 0, extra={"RAPL_Package0_DRAM": (0, 0)})
        b = snap(1, int(4.0 / 3.6e-9), 20_000_000, extra={"RAPL_Package0_DRAM": (int(1.0 / 3.6e-9), 20_000_000)})
        self.d = E.delta(a, b)                                                    # 4 J CPU sur 2 s (DRAM diag 1 J)

    def test_natures_and_hybrid(self):
        row = E.describe_energy(self.d, origin=E.ORIGIN_SIM, ram=E.RamModel(10.0, "test"))
        self.assertTrue(row["energy_class"].startswith("simulated_"))
        self.assertEqual(row["data_origin"], "simulated")
        self.assertIn("not_external_wattmeter", row["nature_cpu"])
        self.assertIn("not_whole_machine", row["nature_cpu"])
        self.assertAlmostEqual(row["energy_ram_modelled_j"], 20.0)               # 10 W x 2 s, MODÈLE
        self.assertEqual(row["energy_ram_net_j"], 0.0)
        self.assertEqual(row["ram_net_nature"], E.RAM_NET_NATURE)
        self.assertIn("modelled", row["nature_ram"])
        self.assertAlmostEqual(row["energy_total_hybrid_j"], 4.0 + 20.0, places=6)    # PKG + RAM modélisée, sans DRAM diag
        self.assertIn("hybrid", row["nature_hybrid"])
        self.assertAlmostEqual(row["diag_dram_j"], 1.0, places=6)                 # diagnostic séparé, hors total
        self.assertEqual(row["validation_status"], "NOT_VALIDATED")
        self.assertFalse(row["energy_reportable"])                                # non caractérisé => jamais « publiable »

    def test_hardware_origin_label_and_no_baseline(self):
        row = E.describe_energy(self.d, origin=E.ORIGIN_HW)
        self.assertEqual(row["energy_class"], "pending_characterisation")
        self.assertEqual(row["net_status"], "no_baseline")
        self.assertIsNone(row["energy_cpu_pkg_net_j"])
        self.assertIsNone(row["energy_total_hybrid_j"])


class _FakeEmi:
    def __init__(self, devices, bad=None):
        self.devices = devices
        self.calls = 0
        if bad:
            setattr(self, bad, None)

    def list_emi_device_paths(self):
        return list(self.devices)

    def _read_device_channels(self, p):
        return list(self.devices[p])

    def _read_device_measurements(self, p, n):
        self.calls += 1
        return [(1000 * (i + 1) * self.calls, 5000 * self.calls) for i in range(n)]


class TestWindowsBackendInjected(unittest.TestCase):
    CH = ["RAPL_Package0_PKG", "RAPL_Package0_DRAM", "RAPL_Package0_PP0", "RAPL_Package0_PP1"]

    def test_selection_and_read(self):
        be = E.WindowsEmiBackend(emi_module=_FakeEmi({"devA": ["other"], "devB": self.CH}))
        self.assertEqual(be.channel_names(), self.CH)
        rd = E.EnergyReader(be)
        s = rd.snapshot()
        self.assertEqual(s.counters["RAPL_Package0_PKG"], (1000, 5000))
        self.assertEqual(s.counters["RAPL_Package0_DRAM"], (2000, 5000))
        self.assertFalse(be.is_simulated)
        self.assertEqual(rd.origin, E.ORIGIN_HW)

    def test_errors_are_explicit(self):
        with self.assertRaises(E.BackendUnavailable):
            E.WindowsEmiBackend(emi_module=_FakeEmi({}))
        with self.assertRaises(E.BackendUnavailable):
            E.WindowsEmiBackend(emi_module=_FakeEmi({"d": ["autre"]}))
        with self.assertRaises(E.BackendUnavailable):
            E.WindowsEmiBackend(emi_module=_FakeEmi({"d": self.CH}, bad="_read_device_measurements"))

    def test_duplicate_channel_names_made_unique(self):
        be = E.WindowsEmiBackend(emi_module=_FakeEmi({"d": ["RAPL_Package0_PKG", "RAPL_Package0_PKG", "x"]}))
        self.assertEqual(len(set(be.channel_names())), 3)


class TestIndependence(unittest.TestCase):
    def test_no_import_of_previous_versions(self):
        import ast
        here = os.path.dirname(os.path.abspath(__file__))
        stale = {"energy_profiling", "energy_profiling_v41", "energy_profiling_v51", "energy_profiling_v52",
                 "exp_config", "exp_config_v51", "exp_config_v52"}
        for f in ("v6_energy.py", "v6_profiling.py", "v6_encoder_profiler.py", "v6_decoder_profiler.py"):
            with open(os.path.join(here, f), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            roots = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    roots |= {a.name.split(".")[0] for a in n.names}
                elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                    roots.add(n.module.split(".")[0])
            self.assertFalse(roots & stale, f"{f} importe un module d'une version précédente : {roots & stale}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
