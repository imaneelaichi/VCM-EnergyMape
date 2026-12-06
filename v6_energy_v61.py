# -*- coding: utf-8 -*-
"""
v6_energy.py -- VCM-EnergyMap V6 : lecture DIRECTE du compteur d'énergie du CPU (RAPL Package via Windows EMI),
caractérisation de ce compteur, baselines à vide, énergie nette, énergie RAM modélisée, étiquettes de nature.

MODULE INDÉPENDANT : n'importe AUCUN module V3/V4/V4.1/V5/V5.1/V5.2 ni `energy_profiling*`. Il n'utilise CodeCarbon que
pour ses fonctions de lecture EMI (`codecarbon.core.windows_emi`), optionnellement, et pour rien d'autre.

CE QUE CE MODULE MESURE (et ce qu'il ne mesure pas)
  * ENERGIE CPU PACKAGE = différence de deux lectures du compteur d'énergie `RAPL_Package0_PKG` exposé par Windows EMI
    (énergie en pWh, horodatage matériel en unités de 100 ns). C'est un COMPTEUR MATÉRIEL du processeur dont les valeurs
    sont produites par le micrologiciel du CPU : ce n'est PAS une mesure électrique externe (wattmètre) et PAS la
    consommation de la machine entière. Le package inclut cœurs, uncore et GPU intégré ; il exclut DRAM, écran, disque,
    ventilateurs, pertes d'alimentation.
  * PP0 / PP1 / DRAM : lus à part, DIAGNOSTIC SEULEMENT, jamais additionnés au package ni au total.
  * ENERGIE RAM = MODÈLE de puissance constante x durée (CodeCarbon). Jamais une mesure. Net RAM structurellement nul.
  * TOTAL HYBRIDE = CPU PKG (compteur) + RAM (modèle) : toujours nommé « hybride ».
  * ENERGIE NETTE = brute - P_repos x durée. Les valeurs négatives sont CONSERVÉES telles quelles.
  * ENERGIE NON RÉSOLUE : une énergie dont l'incertitude (quantification, péremption du compteur, latence de lecture,
    bruit mesuré) n'est pas compatible avec la tolérance déclarée, ou dont le compteur n'a pas été caractérisé.
    Elle n'est JAMAIS présentée comme une énergie fiable ni redistribuée à d'autres composants.

ORIGINE DES DONNÉES : chaque ligne porte `data_origin` ("hardware_counter" ou "simulated"). Un résultat issu du backend
simulé n'est jamais une mesure.
"""
from __future__ import annotations

import abc
import argparse
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------------------------------- constantes / unités
PWH_TO_J = 3.6e-9          # 1 pWh = 1e-12 Wh x 3600 J/Wh
J_TO_PWH = 1.0 / PWH_TO_J
HNS_TO_S = 1e-7            # l'horodatage EMI est exprimé en unités de 100 ns
PKG_CHANNEL = "RAPL_Package0_PKG"

ORIGIN_HW = "hardware_counter"
ORIGIN_SIM = "simulated"
VALIDATION_DEFAULT = "NOT_VALIDATED"

NATURE_CPU = "cpu_package_rapl_counter__firmware_estimate__not_external_wattmeter__not_whole_machine"
NATURE_RAM = "ram_modelled_constant_power__not_measured"
NATURE_NET = "net_computed__gross_minus_idle_power_x_time"
NATURE_HYBRID = "hybrid__cpu_pkg_counter_plus_ram_model"
RAM_NET_NATURE = "structural_zero_constant_power_model"
SCOPE_NOTE = ("CPU package (coeurs + uncore + GPU integre) ; DRAM, ecran, disque, ventilateurs, alimentation exclus ; "
              "valeurs produites par le micrologiciel du CPU, pas par un instrument electrique externe")

ST_RESOLVED = "resolved"
ST_UNRESOLVED = "unresolved"
ST_PENDING = "pending_characterisation"
ST_TOL_UNSET = "tolerance_unset"
ST_INVALID = "invalid_counter"


class BackendUnavailable(RuntimeError):
    """Le backend demandé ne peut pas être utilisé sur cette machine (message explicite)."""


# ----------------------------------------------------------------------------------------------- instantanés
@dataclass
class Snapshot:
    """Une lecture de tous les canaux. `t_before/t_after` : perf_counter autour de la lecture (latence = after - before).
    `counters[canal] = (énergie absolue en pWh, horodatage matériel en 100 ns)`."""
    index: int
    t_before: float
    t_after: float
    counters: Dict[str, Tuple[int, int]]

    @property
    def latency_s(self) -> float:
        return self.t_after - self.t_before

    @property
    def t_mid(self) -> float:
        return 0.5 * (self.t_before + self.t_after)


class CounterBackend(abc.ABC):
    """Source de compteurs. `read()` retourne {canal: (energie_pWh, horodatage_100ns)} pour TOUS les canaux."""
    is_simulated = False

    @abc.abstractmethod
    def channel_names(self) -> List[str]:
        ...

    @abc.abstractmethod
    def read(self) -> Dict[str, Tuple[int, int]]:
        ...

    def describe(self) -> dict:
        return {"backend": type(self).__name__, "is_simulated": self.is_simulated}


class WindowsEmiBackend(CounterBackend):
    """Lecteur réel Windows EMI, via les fonctions de `codecarbon.core.windows_emi` (CodeCarbon 3.3.2 : API privée
    `list_emi_device_paths`, `_read_device_channels`, `_read_device_measurements`). Chaque lecture ouvre, interroge
    puis ferme le périphérique : sa LATENCE est mesurée par `measure_read_latency`, jamais supposée.
    `emi_module` est injectable (tests) ; sans lui, Windows et CodeCarbon sont exigés."""

    REQUIRED = ("list_emi_device_paths", "_read_device_channels", "_read_device_measurements")

    def __init__(self, pkg_channel: str = PKG_CHANNEL, emi_module=None):
        if emi_module is None:
            if not sys.platform.startswith("win"):
                raise BackendUnavailable("Windows EMI exige Windows (sys.platform=%s)" % sys.platform)
            try:
                import codecarbon.core.windows_emi as emi_module   # noqa: PLC0415
            except Exception as e:                                 # noqa: BLE001
                raise BackendUnavailable(f"import de codecarbon.core.windows_emi impossible : {e!r}") from e
        for fn in self.REQUIRED:
            if not callable(getattr(emi_module, fn, None)):
                raise BackendUnavailable(f"API CodeCarbon absente ou différente : {fn} (version non supportée)")
        self._emi = emi_module
        paths = list(emi_module.list_emi_device_paths())
        if not paths:
            raise BackendUnavailable("aucun périphérique EMI présent")
        self._device = None
        self._names: List[str] = []
        seen = []
        for p in paths:
            names = list(emi_module._read_device_channels(p))
            seen.append((p, names))
            if pkg_channel in names:
                self._device, self._names = p, names
                break
        if self._device is None:
            raise BackendUnavailable(f"canal {pkg_channel} introuvable ; canaux vus : {seen}")
        # noms uniques (si doublons : suffixe d'index)
        counts: Dict[str, int] = {}
        keys = []
        for i, n in enumerate(self._names):
            counts[n] = counts.get(n, 0) + 1
            keys.append(n if counts[n] == 1 else f"{n}#{i}")
        self._keys = keys
        self._n = len(self._names)
        self.pkg_channel = pkg_channel

    def channel_names(self) -> List[str]:
        return list(self._keys)

    def read(self) -> Dict[str, Tuple[int, int]]:
        meas = self._emi._read_device_measurements(self._device, self._n)
        if len(meas) < self._n:
            raise RuntimeError(f"lecture EMI incomplète : {len(meas)} canaux sur {self._n}")
        return {k: (int(meas[i][0]), int(meas[i][1])) for i, k in enumerate(self._keys)}

    def describe(self) -> dict:
        d = super().describe()
        d.update({"device_path": self._device, "channels": list(self._keys), "pkg_channel": self.pkg_channel,
                  "api": "codecarbon.core.windows_emi (fonctions privées)"})
        return d


class SimulatedBackend(CounterBackend):
    """Backend SIMULÉ pour les tests : intègre une puissance connue (réglable avec `set_power`) en temps réel, avec une
    granularité de mise à jour (`update_period_s`), une quantification (`quantum_pwh`), une latence de lecture et un bruit
    de lecture optionnels. TOUT résultat issu de ce backend est étiqueté `simulated`."""
    is_simulated = True

    def __init__(self, power_w: float = 5.0, update_period_s: float = 0.0, quantum_pwh: float = 1.0,
                 latency_s: float = 0.0, noise_pwh: float = 0.0, seed: int = 0,
                 channel_scales: Optional[Dict[str, float]] = None, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._t0 = clock()
        self._hist: List[Tuple[float, float, float]] = [(0.0, 0.0, float(power_w))]   # (t, E_pWh_cum, P_W)
        self.update_period_s = float(update_period_s)
        self.quantum_pwh = float(quantum_pwh)
        self.latency_s = float(latency_s)
        self.noise_pwh = float(noise_pwh)
        self._rng = random.Random(seed)
        self.scales = channel_scales or {PKG_CHANNEL: 1.0, "RAPL_Package0_PP0": 0.6, "RAPL_Package0_PP1": 0.1,
                                          "RAPL_Package0_DRAM": 0.15}
        self.n_reads = 0

    def _now(self) -> float:
        return self._clock() - self._t0

    def set_power(self, power_w: float) -> None:
        t = self._now()
        self._hist.append((t, self._energy_at(t), float(power_w)))

    def _energy_at(self, t: float) -> float:
        for ti, ei, pi in reversed(self._hist):
            if ti <= t:
                return ei + pi * (t - ti) * J_TO_PWH
        return 0.0

    def channel_names(self) -> List[str]:
        return list(self.scales)

    def read(self) -> Dict[str, Tuple[int, int]]:
        self.n_reads += 1
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        t = self._now()
        tick = (math.floor(t / self.update_period_s) * self.update_period_s) if self.update_period_s > 0 else t
        e = self._energy_at(tick)
        out = {}
        for name, s in self.scales.items():
            v = e * s
            v = math.floor(v / self.quantum_pwh) * self.quantum_pwh
            if self.noise_pwh > 0:
                v += self._rng.gauss(0.0, self.noise_pwh)
            out[name] = (int(v), int(tick / HNS_TO_S))
        return out

    def describe(self) -> dict:
        d = super().describe()
        d.update({"update_period_s": self.update_period_s, "quantum_pwh": self.quantum_pwh,
                  "latency_s": self.latency_s, "noise_pwh": self.noise_pwh,
                  "WARNING": "SIMULATION : aucune de ces valeurs n'est une mesure"})
        return d


class EnergyReader:
    """Prend des instantanés horodatés ; garde les latences de lecture (diagnostic)."""

    def __init__(self, backend: CounterBackend, pkg_channel: str = PKG_CHANNEL,
                 clock: Callable[[], float] = time.perf_counter, keep_latencies: int = 200000):
        names = backend.channel_names()
        if pkg_channel not in names:
            raise BackendUnavailable(f"canal {pkg_channel} absent du backend : {names}")
        self.backend = backend
        self.pkg_channel = pkg_channel
        self.clock = clock
        self.n_snapshots = 0
        self.latencies: Deque[float] = deque(maxlen=keep_latencies)

    @property
    def origin(self) -> str:
        return ORIGIN_SIM if self.backend.is_simulated else ORIGIN_HW

    def snapshot(self) -> Snapshot:
        t0 = self.clock()
        c = self.backend.read()
        t1 = self.clock()
        s = Snapshot(self.n_snapshots, t0, t1, c)
        self.n_snapshots += 1
        self.latencies.append(t1 - t0)
        return s


# ----------------------------------------------------------------------------------------------- différences
@dataclass
class CounterDelta:
    """Différence EXACTE (entiers) entre deux instantanés. `i0 -> i1` : indices d'instantanés ; fusionnables si contigus."""
    i0: int
    i1: int
    d_pwh: int
    d_hns: int
    dt_perf_s: float
    latency_a_s: float
    latency_b_s: float
    diag_d_pwh: Dict[str, int] = field(default_factory=dict)
    flags: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(
            flag in self.flags
            for flag in (
                "counter_decreased",
                "timestamp_not_advancing",
            )
        )

    @property
    def e_pkg_j(self) -> float:
        return self.d_pwh * PWH_TO_J if self.ok else float("nan")

    @property
    def dt_emi_s(self) -> float:
        return self.d_hns * HNS_TO_S

    @property
    def p_avg_w(self) -> float:
        return self.e_pkg_j / self.dt_emi_s if (self.ok and self.d_hns > 0) else float("nan")

    def diag_j(self) -> Dict[str, float]:
        return {k: v * PWH_TO_J for k, v in self.diag_d_pwh.items()}


def delta(a: Snapshot, b: Snapshot, pkg: str = PKG_CHANNEL) -> CounterDelta:
    flags: List[str] = []
    d_pwh = b.counters[pkg][0] - a.counters[pkg][0]
    d_hns = b.counters[pkg][1] - a.counters[pkg][1]
    if d_pwh < 0:
        flags.append("counter_decreased")
    if d_hns <= 0:
        flags.append("timestamp_not_advancing")
    diag = {}
    for name in b.counters:
        if name == pkg or name not in a.counters:
            continue
        dd = b.counters[name][0] - a.counters[name][0]
        diag[name] = dd
        if dd < 0:
            flags.append(f"diag_counter_decreased:{name}")
    return CounterDelta(a.index, b.index, int(d_pwh), int(d_hns), b.t_mid - a.t_mid, a.latency_s, b.latency_s, diag,
                        tuple(flags))


def merge_deltas(parts: Sequence[CounterDelta]) -> CounterDelta:
    """Fusionne des différences CONTIGUËS (i1 de l'une = i0 de la suivante) : l'énergie du groupe est la somme exacte."""
    if not parts:
        raise ValueError("rien à fusionner")
    for p, q in zip(parts[:-1], parts[1:]):
        if p.i1 != q.i0:
            raise ValueError(f"intervalles non contigus : {p.i0}->{p.i1} puis {q.i0}->{q.i1}")
    diag: Dict[str, int] = {}
    for p in parts:
        for k, v in p.diag_d_pwh.items():
            diag[k] = diag.get(k, 0) + v
    flags = tuple(sorted({f for p in parts for f in p.flags}))
    return CounterDelta(parts[0].i0, parts[-1].i1, sum(p.d_pwh for p in parts), sum(p.d_hns for p in parts),
                        sum(p.dt_perf_s for p in parts), parts[0].latency_a_s, parts[-1].latency_b_s, diag, flags)


def verify_partition(total: CounterDelta, parts: Sequence[CounterDelta]) -> dict:
    """Contrôle de cohérence segments / total : égalité EXACTE des entiers (pWh et 100 ns)."""
    s_pwh, s_hns = sum(p.d_pwh for p in parts), sum(p.d_hns for p in parts)
    contiguous = all(p.i1 == q.i0 for p, q in zip(parts[:-1], parts[1:])) and (
        not parts or (parts[0].i0 == total.i0 and parts[-1].i1 == total.i1))
    return {"total_d_pwh": total.d_pwh, "sum_d_pwh": s_pwh, "error_pwh": total.d_pwh - s_pwh,
            "total_d_hns": total.d_hns, "sum_d_hns": s_hns, "error_hns": total.d_hns - s_hns,
            "contiguous": contiguous, "exact": (total.d_pwh == s_pwh and total.d_hns == s_hns and contiguous)}


# ----------------------------------------------------------------------------------------------- caractérisation
def _quantile(v: Sequence[float], q: float) -> float:
    s = sorted(v)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def measure_read_latency(reader: EnergyReader, n: int = 300, warmup: int = 10) -> dict:
    """Latence d'une lecture (perf_counter autour de `read`) sur n lectures consécutives."""
    for _ in range(warmup):
        reader.snapshot()
    lat = [reader.snapshot().latency_s for _ in range(n)]
    return {"n": n, "median_s": statistics.median(lat), "mean_s": statistics.fmean(lat), "p95_s": _quantile(lat, 0.95),
            "max_s": max(lat), "min_s": min(lat)}


def measure_granularity(reader: EnergyReader, duration_s: float = 5.0, max_reads: int = 400000) -> dict:
    """Interroge le compteur en boucle serrée pendant `duration_s` : période de mise à jour (de l'horodatage et de
    l'énergie), fraction de lectures « périmées », plus petit incrément d'énergie non nul (borne de la quantification)."""
    pk = reader.pkg_channel
    t_end = reader.clock() + duration_s
    seq: List[Tuple[int, int]] = []
    while reader.clock() < t_end and len(seq) < max_reads:
        s = reader.snapshot()
        seq.append(s.counters[pk])
    ts_changes = [seq[i][1] for i in range(len(seq)) if i == 0 or seq[i][1] != seq[i - 1][1]]
    ts_intervals = [(b - a) * HNS_TO_S for a, b in zip(ts_changes[:-1], ts_changes[1:])]
    e_change_times = [seq[i][1] for i in range(1, len(seq)) if seq[i][0] != seq[i - 1][0]]
    e_intervals = [(b - a) * HNS_TO_S for a, b in zip(e_change_times[:-1], e_change_times[1:]) if b > a]
    steps = [seq[i][0] - seq[i - 1][0] for i in range(1, len(seq)) if seq[i][0] != seq[i - 1][0]]
    pos = [x for x in steps if x > 0]
    stale = sum(1 for i in range(1, len(seq)) if seq[i][1] == seq[i - 1][1]) / max(1, len(seq) - 1)
    
    return {
        "n_reads": len(seq),
        "duration_s": duration_s,

        "timestamp_update_period_s": (
            statistics.median(ts_intervals)
            if ts_intervals else float("nan")
        ),

        "observed_energy_change_interval_s": (
            statistics.median(e_intervals)
            if e_intervals else float("nan")
        ),

        "n_distinct_timestamps": len(ts_changes),
        "n_energy_updates": len(steps),
        "stale_read_fraction": stale,

        "min_observed_positive_step_pwh": (
            min(pos) if pos else float("nan")
        ),

        "median_observed_positive_step_pwh": (
            statistics.median(pos) if pos else float("nan")
        ),

        "n_negative_steps": sum(1 for x in steps if x < 0)
    }


def busy_wait(seconds: float, clock: Callable[[], float] = time.perf_counter) -> None:
    end = clock() + seconds
    while clock() < end:
        pass



def measure_noise(reader: EnergyReader, durations_s: Sequence[float], reps: int = 6,
                  load: Optional[Callable[[float], None]] = None,
                  sleep: Callable[[float], None] = time.sleep,
                  label: str = "idle") -> dict:
    """
    Caractérise la variabilité énergétique observée pour chaque durée.

    IMPORTANT :
    Cette fonction mesure la répétabilité dans une condition donnée.
    Elle ne prétend pas isoler le bruit intrinsèque du compteur RAPL.

    Les statistiques sont calculées séparément pour chaque durée.
    Les coefficients s0/s1 ne sont volontairement pas estimés ici.
    """

    if reps < 2:
        raise ValueError("reps doit être >= 2")

    if not durations_s or any(
        not math.isfinite(float(T)) or float(T) <= 0
        for T in durations_s
    ):
        raise ValueError("Toutes les durées doivent être positives et finies")

    
    work = load or sleep
    rows = []

    # Préparer toutes les répétitions.
    schedule = [
        (float(T), rep)
        for T in durations_s
        for rep in range(reps)
    ]

    # Randomiser l'ordre des mesures.
    rng = random.Random(20261128)
    rng.shuffle(schedule)

    # Stocker les mesures par durée.
    results = {
        float(T): {
            "energies": [],
            "powers": [],
            "durations": [],
            "invalid": 0,
            "execution_order": [],
        }
        for T in durations_s
    }

    # Exécuter les mesures dans l'ordre randomisé.
    for sequence_index, (T, rep) in enumerate(schedule):

        a = reader.snapshot()
        work(T)
        b = reader.snapshot()

        d = delta(a, b, reader.pkg_channel)

        result = results[T]

        result["execution_order"].append({
            "sequence_index": sequence_index + 1,
            "repetition": rep + 1,
        })

        if d.ok and d.d_hns > 0 and d.e_pkg_j >= 0:
            result["energies"].append(float(d.e_pkg_j))
            result["powers"].append(float(d.p_avg_w))
            result["durations"].append(float(d.dt_emi_s))
        else:
            result["invalid"] += 1

    # Calculer les statistiques séparément pour chaque durée.
    for T in durations_s:

        result = results[float(T)]

        energies = result["energies"]
        powers = result["powers"]
        durations = result["durations"]
        invalid = result["invalid"]


        row = {
            "T_s": float(T),
            "requested_reps": int(reps),
            "n": len(energies),
            "n_invalid": invalid,
            "valid_fraction": len(energies) / reps,
            "mean_dt_emi_s": None,
            "std_dt_s": None,
            "mean_e_j": None,
            "std_e_raw_j": None,
            "mean_p_w": None,
            "std_p_w": None,
            "median_p_w": None,
            "mad_p_w": None,
            "robust_std_p_w": None,
            "residual_std_e_j": None,
            "energies_j": energies,
            "powers_w": powers,
            "durations_emi_s": durations,
            "execution_order": result["execution_order"],
        }

        if len(energies) >= 2:
            median_p = statistics.median(powers)
            mad_p = statistics.median(
                [abs(p - median_p) for p in powers]
            )

            residuals = [
                e - median_p * dt
                for e, dt in zip(energies, durations)
            ]

            row.update({
                "mean_dt_emi_s": statistics.fmean(durations),
                "std_dt_s": statistics.stdev(durations),
                "mean_e_j": statistics.fmean(energies),
                "std_e_raw_j": statistics.stdev(energies),
                "mean_p_w": statistics.fmean(powers),
                "std_p_w": statistics.stdev(powers),
                "median_p_w": median_p,
                "mad_p_w": mad_p,
                "robust_std_p_w": 1.4826 * mad_p,
                "residual_std_e_j": statistics.stdev(residuals),
            })

        rows.append(row)

    return {
        "random_seed": 20261128,
        "condition": label,
        "reps": int(reps),
        "method": "within_duration_repeatability",
        "interpretation": (
            "Variabilite observee entre repetitions. "
            "Ne represente pas le bruit intrinseque du compteur."
        ),
        "per_duration": rows,
        "fit": {
            "s0_j": None,
            "s1_w": None,
            "note": (
                "Aucun ajustement s0/s1 : "
                "modele d'incertitude a valider separement."
            ),
        },
    }


@dataclass
class CounterCharacterization:
    """Caractérisation du compteur sur CETTE machine. Sans elle, aucune énergie n'est déclarée « résolue »."""
    created: str
    backend: dict
    is_simulated: bool
    read_latency: dict
    granularity: dict
    noise: List[dict]
    environment: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "CounterCharacterization":
        return CounterCharacterization(d["created"], d["backend"], d["is_simulated"], d["read_latency"],
                                       d["granularity"], d["noise"], d.get("environment", {}), d.get("notes", []))

    
    def adequacy(self) -> dict:
        """
        Vérifie l'intégrité et la complétude de la caractérisation.

        IMPORTANT :
        Une caractérisation adéquate ne signifie pas que
        l'incertitude énergétique est suffisamment faible.
        Cette décision sera prise séparément.
        """
        reasons = []
        checks = {}

        g = self.granularity or {}

        # 1. Monotonie du compteur
        negative = g.get("n_negative_steps")

        if negative is None or not isinstance(negative, (int, float)):
            reasons.append("nombre de decrements du compteur inconnu")
            checks["monotonicity"] = False
        elif negative > 0:
            reasons.append(
                f"compteur non monotone : {negative} decrements observes"
            )
            checks["monotonicity"] = False
        else:
            checks["monotonicity"] = True
        
        # 2. Activite temporelle observee du compteur
        # Ces intervalles sont des observations, pas des proprietes
        # materielles validees du compteur.

        observed_interval = g.get(
            "observed_energy_change_interval_s"
        )

        timestamp_interval = g.get(
            "timestamp_update_period_s"
        )

        observed_activity_ok = any(
            isinstance(value, (int, float))
            and math.isfinite(value)
            and value > 0
            for value in (observed_interval, timestamp_interval)
        )

        checks["observed_counter_activity"] = observed_activity_ok

        if not observed_activity_ok:
            reasons.append(
                "aucune activite temporelle valide observee"
            )

        # 3. Statistiques de repetabilite
        valid_conditions = []

        for condition in self.noise or []:
            rows = condition.get("per_duration", [])
            valid_rows = []

            for row in rows:
                n = row.get("n", 0)
                std_p = row.get("std_p_w")
                median_p = row.get("median_p_w")

                if (
                    isinstance(n, int)
                    and n >= 2
                    and std_p is not None
                    and math.isfinite(std_p)
                    and std_p >= 0
                    and median_p is not None
                    and math.isfinite(median_p)
                ):
                    valid_rows.append(row)

            if valid_rows:
                valid_conditions.append({
                    "condition": condition.get("condition", "unknown"),
                    "valid_durations": len(valid_rows),
                    "rows": valid_rows,
                })

        checks["repeatability"] = len(valid_conditions) > 0

        if not valid_conditions:
            reasons.append(
                "aucune statistique de repetabilite valide"
            )

        # 4. Informations sur le backend
        checks["backend_known"] = isinstance(self.backend, dict) and bool(self.backend)

        if not checks["backend_known"]:
            reasons.append("informations du backend absentes")

        return {
            "ok": not reasons,
            "reasons": reasons,
            "checks": checks,
            "valid_conditions": [
                {
                    "condition": c["condition"],
                    "valid_durations": c["valid_durations"],
                }
                for c in valid_conditions
            ],
            "interpretation": (
                "Integrite et completude verifiees uniquement. "
                "La precision energetique reste a evaluer separement."
            ),
        }

    def save(self, path: str) -> None:
        d = self.to_json()
        d["adequacy"] = self.adequacy()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False, default=str)

    @staticmethod
    def load(path: str) -> "CounterCharacterization":
        with open(path, encoding="utf-8") as f:
            return CounterCharacterization.from_json(json.load(f))


def environment_info() -> dict:
    info = {"platform": platform.platform(), "python": sys.version.split()[0], "machine": platform.machine(),
            "processor": platform.processor(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import importlib.metadata as imd
        info["codecarbon"] = imd.version("codecarbon")
    except Exception:                                                       # noqa: BLE001
        info["codecarbon"] = None
    try:
        import psutil
        info["cpu_count_logical"] = psutil.cpu_count(True)
        info["cpu_count_physical"] = psutil.cpu_count(False)
        info["cpu_percent_1s"] = psutil.cpu_percent(interval=1.0)
        b = psutil.sensors_battery()
        info["battery"] = None if b is None else {"percent": b.percent, "power_plugged": b.power_plugged}
    except Exception:                                                       # noqa: BLE001
        pass
    if sys.platform.startswith("win"):
        try:
            import subprocess
            r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10)
            info["power_scheme"] = r.stdout.strip()
        except Exception:                                                   # noqa: BLE001
            pass
    return info



def characterise(reader: EnergyReader, *, latency_n: int = 300, granularity_s: float = 5.0,
                 noise_durations_s: Sequence[float] = (0.5, 1.0, 2.0, 5.0), noise_reps: int = 6,
                 with_load: bool = False, sleep: Callable[[float], None] = time.sleep) -> CounterCharacterization:
    """Caractérise la latence, la granularité et la répétabilité énergétique."""

    # Paramètres de stabilisation.
    initial_stabilization_s = 30.0
    post_granularity_stabilization_s = 10.0

    # 1. Stabilisation initiale.
    sleep(initial_stabilization_s)

    # 2. Latence et granularité.
    lat = measure_read_latency(reader, latency_n)
    gran = measure_granularity(reader, granularity_s)

    # 3. Stabilisation après la granularité.
    sleep(post_granularity_stabilization_s)

    # 4. Répétabilité au repos.
    noise = [
        measure_noise(
            reader, noise_durations_s, noise_reps,
            None, sleep, "idle"
        )
    ]

    # 5. Répétabilité sous charge, si demandée.
    if with_load:
        noise.append(
            measure_noise(
                reader, noise_durations_s, noise_reps,
                busy_wait, sleep, "load_1_thread_busy_wait"
            )
        )

    # 6. Notes du protocole.
    notes = [
        "Caractérisation à machine au repos ; la charge ne couvre qu'un thread si with_load.",
        "Le bruit sous la charge VCM réelle peut être différent : à recaractériser avec le pilote.",
        f"Stabilisation initiale : {initial_stabilization_s} s.",
        f"Stabilisation après granularité : {post_granularity_stabilization_s} s.",
    ]

    if gran.get("n_negative_steps", 0) > 0:
        notes.append(
            f"ALERTE : {gran['n_negative_steps']} décréments du compteur observés."
        )

    if reader.backend.is_simulated:
        notes.insert(
            0,
            "SIMULATION : cette caractérisation ne décrit aucun matériel réel."
        )

    return CounterCharacterization(
        time.strftime("%Y-%m-%d %H:%M:%S"),
        reader.backend.describe(),
        reader.backend.is_simulated,
        lat,
        gran,
        noise,
        environment_info(),
        notes
    )


# ----------------------------------------------------------------------------------------------- résolution

class ResolutionModel:
    """
    Evalue si une mesure energetique peut etre declaree resolue.

    Principe de securite :
    - Une incertitude ne doit jamais etre calculee en supposant un bruit nul.
    - Le modele de bruit doit etre explicitement valide.
    - Sans modele valide, le statut reste pending_characterisation.

    La caracterisation de repetabilite seule ne constitue pas un modele
    d'incertitude energetique.
    """

    def __init__(
        self,
        characterization: Optional[CounterCharacterization] = None,
        rel_tolerance: Optional[float] = None
    ):
        self.ch = characterization
        self.rel_tolerance = rel_tolerance

    def _noise_terms(self, dt: float) -> Optional[float]:
        """
        Retourne le terme de bruit uniquement si toutes les conditions
        possedent un modele explicitement valide.
        Sinon, retourne None.
        """
        if self.ch is None or not self.ch.noise:
            return None

        values = []

        for cond in self.ch.noise:
            fit = cond.get("fit") or {}

            # Validation explicite obligatoire
            if fit.get("validated") is not True:
                return None

            s0 = fit.get("s0_j")
            s1 = fit.get("s1_w")

            if (
                not isinstance(s0, (int, float))
                or not isinstance(s1, (int, float))
                or not math.isfinite(s0)
                or not math.isfinite(s1)
                or s0 < 0
                or s1 < 0
            ):
                return None

            values.append(math.sqrt(s0 ** 2 + (s1 * dt) ** 2))

        return max(values) if values else None

    
    def uncertainty_j(self, e_j: float, dt_s: float) -> Optional[float]:
        """
        Aucune incertitude numerique n'est calculee tant que
        les caracteristiques materielles du compteur et le modele
        d'incertitude ne sont pas independamment valides.

        Les differences observees entre lectures ne sont pas
        assimilees au quantum materiel du compteur.
        """
        if self.ch is None:
            return None

        if (
            not isinstance(e_j, (int, float))
            or not isinstance(dt_s, (int, float))
            or not math.isfinite(e_j)
            or not math.isfinite(dt_s)
            or e_j <= 0
            or dt_s <= 0
        ):
            return None

        if not self.ch.adequacy()["ok"]:
            return None

        # En V6.1, nous ne disposons pas encore :
        # - d'un quantum materiel independamment valide ;
        # - d'une periode de mise a jour energetique validee ;
        # - d'un modele complet d'incertitude experimentalement valide.
        
        # Les statistiques observees ne remplacent pas ces informations.
        return None

    def assess(self, delta_: CounterDelta) -> dict:
        if not delta_.ok or delta_.d_hns <= 0:
            return {
                "status": ST_INVALID,
                "u_e_j": None,
                "u_rel": None,
                "reason": "compteur invalide"
            }

        u = self.uncertainty_j(
            delta_.e_pkg_j,
            delta_.dt_emi_s
        )

        if u is None:
            return {
                "status": ST_PENDING,
                "u_e_j": None,
                "u_rel": None,
                "reason": (
                    "modele d'incertitude incomplet ou non valide"
                )
            }

        u_rel = u / abs(delta_.e_pkg_j)

        if self.rel_tolerance is None:
            return {
                "status": ST_TOL_UNSET,
                "u_e_j": u,
                "u_rel": u_rel,
                "reason": "tolerance relative non declaree"
            }

        if (
            not isinstance(self.rel_tolerance, (int, float))
            or not math.isfinite(self.rel_tolerance)
            or self.rel_tolerance <= 0
        ):
            return {
                "status": ST_PENDING,
                "u_e_j": u,
                "u_rel": u_rel,
                "reason": "tolerance relative invalide"
            }

        return {
            "status": (
                ST_RESOLVED
                if u_rel <= self.rel_tolerance
                else ST_UNRESOLVED
            ),
            "u_e_j": u,
            "u_rel": u_rel,
            "reason": "evaluation selon la tolerance declaree"
        }


# ----------------------------------------------------------------------------------------------- baseline, net, RAM
@dataclass
class IdleWindow:
    e_pkg_j: float
    dt_emi_s: float
    dt_perf_s: float
    p_w: float
    discarded: bool
    flags: Tuple[str, ...] = ()


@dataclass
class IdleBaseline:
    """Baseline à vide mesurée par la MÊME méthode que les mesures. P_repos = ΣE / ΣT (énergie-pondérée) sur les
    fenêtres retenues ; les fenêtres de chauffe sont conservées mais écartées. Toutes les fenêtres sont enregistrées."""
    windows: List[IdleWindow]
    window_s: float
    origin: str

    @property
    def kept(self) -> List[IdleWindow]:
        return [
        w for w in self.windows
        if (
            not w.discarded
            and not w.flags
            and math.isfinite(w.e_pkg_j)
            and w.e_pkg_j >= 0
            and math.isfinite(w.dt_emi_s)
            and w.dt_emi_s > 0
            and math.isfinite(w.p_w)
            and w.p_w >= 0
        )
    ]
    
    @property
    def p_idle_w(self) -> float:
        k = self.kept
        t = sum(w.dt_emi_s for w in k)
        return sum(w.e_pkg_j for w in k) / t if t > 0 else float("nan")

    @property
    def p_idle_std_w(self) -> float:
        ps = [w.p_w for w in self.kept]
        return statistics.stdev(ps) if len(ps) > 1 else float("nan")

    @property
    def n(self) -> int:
        return len(self.kept)

    def to_rows(self) -> List[dict]:
        return [dict(i=i, **asdict(w), origin=self.origin) for i, w in enumerate(self.windows)]


def measure_idle(reader: EnergyReader, window_s: float = 10.0, n_windows: int = 5, warmup_windows: int = 1,
                 sleep: Callable[[float], None] = time.sleep) -> IdleBaseline:
    if not math.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s doit être positif et fini")

    if n_windows < 1:
        raise ValueError("n_windows doit être >= 1")

    if warmup_windows < 0:
        raise ValueError("warmup_windows doit être >= 0")
    
    wins: List[IdleWindow] = []
    for i in range(warmup_windows + n_windows):
        a = reader.snapshot()
        sleep(window_s)
        b = reader.snapshot()
        d = delta(a, b, reader.pkg_channel)
        wins.append(IdleWindow(d.e_pkg_j, d.dt_emi_s, d.dt_perf_s, d.p_avg_w, i < warmup_windows, d.flags))
    return IdleBaseline(wins, window_s, reader.origin)

def energy_j(self, dt_s: float) -> float:
    if not math.isfinite(self.power_w) or self.power_w < 0:
        raise ValueError("La puissance RAM doit être positive ou nulle et finie")

    if not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("La durée doit être positive et finie")

    return self.power_w * dt_s

@dataclass
class RamModel:
    """Énergie RAM MODÉLISÉE (puissance constante x durée)."""
    power_w: float
    source: str

    def __post_init__(self):
        if not math.isfinite(self.power_w) or self.power_w < 0:
            raise ValueError("power_w doit être positif ou nul et fini")

        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source doit être une chaîne non vide")

    def energy_j(self, dt_s: float) -> float:
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s doit être positif et fini")

        return self.power_w * dt_s

    @staticmethod
    def from_codecarbon(tracking_mode: str = "machine") -> Optional["RamModel"]:
        """Meilleur effort : puissance RAM modélisée par CodeCarbon."""
        try:
            from codecarbon.external.ram import RAM
            r = RAM(tracking_mode=tracking_mode)
            return RamModel(
                float(r.total_power().W),
                "codecarbon.external.ram.RAM.total_power (modèle)"
            )
        except Exception:
            return None

def describe_energy(d: CounterDelta, *, origin: str, baseline: Optional[IdleBaseline] = None,
                    resolution: Optional[ResolutionModel] = None, ram: Optional[RamModel] = None,
                    validation_status: str = VALIDATION_DEFAULT) -> dict:
    """Ligne d'énergie standard pour un intervalle (segment, bloc, image). Distingue explicitement : CPU PKG (compteur),
    net (calculé), RAM (modèle), hybride, non résolu. Les valeurs négatives du net sont conservées."""
    def net_energy_j(e_gross_j: float, dt_s: float, p_idle_w: float) -> float:
        """E_net = E_brute - P_repos x T. Aucune troncature : le résultat peut être négatif."""
        return e_gross_j - p_idle_w * dt_s
    res = resolution.assess(d) if resolution else ResolutionModel(None).assess(d)
    status = res["status"]
    e, dt = d.e_pkg_j, d.dt_emi_s
    sim = (origin == ORIGIN_SIM)
    row = {
        "time_emi_s": dt, "time_perf_s": d.dt_perf_s,
        "energy_cpu_pkg_gross_j": e, "power_cpu_pkg_avg_w": d.p_avg_w,
        "energy_resolution_status": status, "energy_u_j": res["u_e_j"], "energy_u_rel": res["u_rel"],
        "energy_reportable": status == ST_RESOLVED,
        "energy_class": ("simulated_" if sim else "") + {
            ST_RESOLVED: "cpu_pkg_rapl_counter_resolved", ST_UNRESOLVED: "UNRESOLVED",
            ST_PENDING: "pending_characterisation", ST_TOL_UNSET: "resolution_unassessed_tolerance_unset",
            ST_INVALID: "invalid_counter"}[status],
        "nature_cpu": NATURE_CPU, "scope_note": SCOPE_NOTE, "data_origin": origin,
        "validation_status": validation_status, "counter_flags": ";".join(d.flags),
    }
    baseline_valid = False
    p0 = float("nan")

    ram_valid = (
    ram is not None
    and math.isfinite(ram.power_w)
    and ram.power_w >= 0
    and isinstance(ram.source, str)
    and bool(ram.source.strip())
    )

    if baseline is not None and baseline.n > 0:
        p0 = baseline.p_idle_w
        baseline_valid = (
            math.isfinite(p0)
            and p0 >= 0
        )

    if (
        baseline_valid
        and d.ok
        and math.isfinite(e)
        and e >= 0
        and math.isfinite(dt)
        and dt > 0
    ):
        net = net_energy_j(e, dt, p0)
        row.update({"energy_cpu_pkg_net_j": net, "power_cpu_pkg_net_avg_w": net / dt, "p_idle_w_used": p0,
                    "idle_n_windows": baseline.n, "idle_std_w": baseline.p_idle_std_w, "net_status": "computed",
                    "nature_net": NATURE_NET})
        if res["u_e_j"] is not None:
            sd = baseline.p_idle_std_w

            if baseline.n > 1 and math.isfinite(sd):
                u_idle = dt * sd / math.sqrt(baseline.n)

                row["energy_net_u_j"] = math.sqrt(
                    res["u_e_j"] ** 2 + u_idle ** 2
                )
            else:
                row["energy_net_u_j"] = None
                row["energy_net_uncertainty_status"] = (
                    "pending_insufficient_idle_windows"
                )
    else:
        if baseline is None or baseline.n == 0:
            net_status = "no_baseline"
        elif not d.ok or d.d_hns <= 0:
            net_status = "invalid_counter"
        elif not baseline_valid:
            net_status = "invalid_baseline"
        else:
            net_status = "invalid_measurement"

        row.update({
            "energy_cpu_pkg_net_j": None,
            "power_cpu_pkg_net_avg_w": None,
            "p_idle_w_used": None,
            "net_status": net_status,
            "nature_net": NATURE_NET
        })
    if ram_valid and math.isfinite(dt) and dt > 0:
        e_ram = ram.energy_j(dt)

        hybrid_valid = (
            d.ok
            and math.isfinite(e)
            and math.isfinite(e_ram)
            and e >= 0
        )

        row.update({
            "energy_ram_modelled_j": e_ram,
            "ram_power_model_w": ram.power_w,
            "ram_model_source": ram.source,
            "energy_ram_net_j": 0.0,
            "ram_net_nature": RAM_NET_NATURE,
            "nature_ram": NATURE_RAM,
            "energy_total_hybrid_j": (
                e + e_ram if hybrid_valid else None
            ),
            "hybrid_status": (
                "computed_modelled_hybrid"
                if hybrid_valid else "invalid_cpu_pkg_counter"
            ),
            "nature_hybrid": NATURE_HYBRID
        })
    else:
        row.update({
            "energy_ram_modelled_j": None,
            "ram_power_model_w": None,
            "ram_model_source": None,
            "energy_ram_net_j": None,
            "ram_net_nature": RAM_NET_NATURE,
            "nature_ram": NATURE_RAM,
            "energy_total_hybrid_j": None,
            "hybrid_status": (
                "ram_model_unavailable"
                if ram is None
                else (
                    "invalid_ram_model"
                    if not ram_valid
                    else "invalid_duration"
                )
            ),
            "nature_hybrid": NATURE_HYBRID
        })
    for k, v in d.diag_j().items():
        row["diag_" + k.replace("RAPL_Package0_", "").lower() + "_j"] = v      # diagnostic uniquement (hors totaux)
    return row


# ----------------------------------------------------------------------------------------------- CLI
def _make_backend(kind: str) -> CounterBackend:
    if kind == "windows":
        return WindowsEmiBackend()
    if kind == "sim":
        return SimulatedBackend(power_w=4.0, update_period_s=0.005, quantum_pwh=2000.0, latency_s=0.0005,
                                noise_pwh=0.0)
    raise SystemExit(f"backend inconnu : {kind}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VCM-EnergyMap V6 : diagnostic du compteur d'énergie (latence, granularité, bruit)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose", help="caractérise le compteur (machine AU REPOS) et écrit les résultats bruts")
    d.add_argument("--backend", choices=["windows", "sim"], default="windows")
    d.add_argument("--out", required=True, help="dossier NOUVEAU (refuse un dossier non vide)")
    d.add_argument("--latency-n", type=int, default=300)
    d.add_argument("--granularity-s", type=float, default=5.0)
    d.add_argument("--noise-durations", default="0.5,1,2,5")
    d.add_argument("--noise-reps", type=int, default=6)
    d.add_argument("--with-load", action="store_true", help="ajoute le bruit sous charge (1 thread, boucle active)")
    s = sub.add_parser("selftest", help="exécute la caractérisation sur le backend SIMULÉ (aucune mesure réelle)")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        a = ap.parse_args(["diagnose", "--backend", "sim", "--out", os.path.join(os.getcwd(), "_v6_selftest_sim_out"),
                           "--granularity-s", "1", "--noise-durations", "0.1,0.2,0.4", "--noise-reps", "4"])
    out = a.out
    if os.path.exists(out) and os.listdir(out):
        print(f"[REFUSÉ] {out} existe et n'est pas vide : aucun écrasement", file=sys.stderr)
        return 2
    try:
        backend = _make_backend(a.backend)
    except BackendUnavailable as e:
        print(f"[BACKEND INDISPONIBLE] {e}", file=sys.stderr)
        return 3
    os.makedirs(out, exist_ok=True)
    reader = EnergyReader(backend)
    print(f"Backend : {backend.describe()}")
    print("La machine doit être AU REPOS (aucune autre expérience, branchée secteur, applications fermées).")
    ch = characterise(reader, latency_n=a.latency_n, granularity_s=a.granularity_s,
                      noise_durations_s=[float(x) for x in a.noise_durations.split(",")], noise_reps=a.noise_reps,
                      with_load=a.with_load)
    ch.save(os.path.join(out, "counter_characterisation.json"))
    print("latence de lecture :", ch.read_latency)
    print("granularité        :", ch.granularity)
    for n in ch.noise:
        print("bruit              :", n["condition"], n["fit"])
    adq = ch.adequacy()
    print("adéquation         :", "OK" if adq["ok"] else "INADÉQUATE -> " + "; ".join(adq["reasons"]))
    print("Écrit :", os.path.join(out, "counter_characterisation.json"))
    if backend.is_simulated:
        print("RAPPEL : backend SIMULÉ -> ceci n'est PAS une caractérisation de votre matériel.")

    adq = ch.adequacy()
    print("adéquation         :", "OK" if adq["ok"] else "INADÉQUATE -> " + "; ".join(adq["reasons"]))


    # Test logiciel de la resolution energetique
    test_delta = CounterDelta(
        i0=0,
        i1=1,
        d_pwh=111_111_111,
        d_hns=1_000_000,
        dt_perf_s=0.1,
        latency_a_s=0.001,
        latency_b_s=0.001,
    )

    resolution = ResolutionModel(
        characterization=ch
    )

    test_result = describe_energy(
        test_delta,
        origin=ORIGIN_SIM,
        resolution=resolution
    )

    print("\n--- TEST DE RESOLUTION ENERGETIQUE ---")
    print("Status            :", test_result["energy_resolution_status"])
    print("Incertitude       :", test_result["energy_u_j"])
    print("Incertitude rel.  :", test_result["energy_u_rel"])
    print("Energy reportable :", test_result["energy_reportable"])

    expected_status = ST_PENDING
    test_passed = (
        test_result["energy_resolution_status"] == expected_status
        and test_result["energy_reportable"] is False
    )

    print(
        "TEST RESOLUTION   :",
        "PASS" if test_passed else "FAIL"
    )

    if not test_passed:
        raise RuntimeError(
            "Le ResolutionModel accepte une resolution non validee."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
