# -*- coding: utf-8 -*-
"""
v6_profiling.py -- VCM-EnergyMap V6 : chronologie d'énergie PARTITIONNÉE, branchée sur le `Profiler` existant.

PRINCIPE
  `V6Profiler` hérite de `profiling.Profiler` (non modifié) et est passé au codec à la place du profileur de base :
  le codec appelle déjà `prof.stage(name)` et `prof.add(name, seconds)` ; aucune ligne du codec n'est changée.
  À chaque frontière (début d'image, entrée/sortie d'un stage de premier niveau, fin d'image) UN instantané des compteurs
  est pris. L'image est ainsi PARTITIONNÉE en segments consécutifs :
      stage 1 | intervalle | stage 2 | intervalle | ... | intervalle
  L'énergie d'un segment est la différence de deux instantanés (entiers exacts) : la somme des segments est EXACTEMENT
  l'énergie de l'image (identité vérifiée par `FrameEnergy.check()`), il ne peut donc pas y avoir de double comptage.
  * Les `prof.add` directs du codec (accumulateurs des boucles entrelacées) ne créent PAS d'instantané : ils sont rattachés
    à l'intervalle où ils ont eu lieu. Leurs temps sont conservés (sous-opérations), mais AUCUNE énergie n'est attribuée aux
    sous-opérations : l'énergie existe pour l'intervalle (bloc) entier.
  * Un intervalle sans stage ni accumulateur est un intervalle NON ATTRIBUÉ (latence d'instrumentation + code intermédiaire) :
    il est identifié, jamais redistribué.

CLASSIFICATION (générique)
  Les tables composant <-> fonctions réelles vivent dans `v6_encoder_profiler.py` et `v6_decoder_profiler.py`.
  Ce module fournit les types (`ComponentSpec`, `BlockSpec`, `GroupSpec`, `CodecMapping`) et `classify_frame`/`component_rows`.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from profiling import Profiler                         # projet VCM, non modifié

import v6_energy_v61 as E


# ----------------------------------------------------------------------------------------------- segments / images
@dataclass
class Segment:
    seq: int
    kind: str                                  # "stage" | "gap"
    name: str                                  # nom du stage, ou "gap:<précédent>-><suivant>"
    prev_stage: Optional[str]
    next_stage: Optional[str]
    delta: E.CounterDelta
    time_profiler_s: Optional[float] = None    # durée vue par Profiler.stage (stage uniquement)
    virtual_adds: List[Tuple[str, float]] = field(default_factory=list)    # accumulateurs rattachés à un intervalle
    nested: List[Tuple[str, float]] = field(default_factory=list)          # stages imbriqués (temps seulement)


@dataclass
class FrameEnergy:
    ordinal: int
    idx: int
    ftype: str
    direction: str
    phase: str
    context: dict
    snapshots: List[E.Snapshot]
    segments: List[Segment]
    total: E.CounterDelta
    origin: str

    def check(self) -> dict:
        """Cohérence segments / image : égalité exacte des entiers du compteur et de l'horloge matérielle."""
        return E.verify_partition(self.total, [s.delta for s in self.segments])


class V6Profiler(Profiler):
    """Profiler + chronologie d'énergie partitionnée. Les enregistrements de temps du `Profiler` de base (`records`,
    `frames`) restent identiques à ceux d'un `Profiler` non instrumenté (testé)."""

    def __init__(self, reader: E.EnergyReader, device: str = "cpu"):
        super().__init__(device)
        self.reader = reader
        self.context: dict = {}
        self.energy_frames: List[FrameEnergy] = []
        self._fr: Optional[dict] = None
        self._depth = 0
        self._top: Optional[str] = None
        self._ordinal = 0

    # -- instantanés (synchronisation GPU préalable si le profileur de base cible un GPU)
    def _snap(self) -> E.Snapshot:
        self.sync()
        return self.reader.snapshot()

    # -------------------------------------------------------------------------------------------- hooks
    @contextmanager
    def frame(self, idx: int, ftype: str, direction: str):
        st = {"idx": idx, "ftype": ftype, "dir": direction, "phase": self._phase, "snaps": [], "events": [],
              "virtual": [], "stage_seconds": {}, "nested": []}
        st["snaps"].append(self._snap())
        self._fr, self._depth, self._top = st, 0, None
        try:
            with super().frame(idx, ftype, direction):
                yield
        finally:
            st["snaps"].append(self._snap())
            self._fr, self._depth, self._top = None, 0, None
            self._close_frame(st)

    @contextmanager
    def stage(self, name: str, category: Optional[str] = None):
        st = self._fr
        if st is None:                                # hors image : comportement du profileur de base
            with super().stage(name, category):
                yield
            return
        if self._depth > 0:                           # stage imbriqué : temps seulement, pas de partition
            self._depth += 1
            try:
                with super().stage(name, category):
                    yield
            finally:
                self._depth -= 1
            return
        st["snaps"].append(self._snap())
        st["events"].append(("enter", name, len(st["snaps"]) - 1))
        self._depth, self._top = 1, name
        try:
            with super().stage(name, category):
                yield
        finally:
            self._depth, self._top = 0, None
            st["snaps"].append(self._snap())
            st["events"].append(("exit", name, len(st["snaps"]) - 1))

    def add(self, name: str, seconds: float, category: Optional[str] = None):
        super().add(name, seconds, category)
        st = self._fr
        if st is None:
            return
        if self._depth == 0:                          # accumulateur direct du codec (boucle entrelacée)
            st["virtual"].append((len(st["events"]), name, float(seconds)))
        elif self._depth == 1 and name == self._top:  # fin du stage de premier niveau (appel de Profiler.stage)
            st["stage_seconds"][len(st["events"]) - 1] = float(seconds)
        else:                                         # sous-stage ou add imbriqué
            st["nested"].append((len(st["events"]) - 1, name, float(seconds)))

    # -------------------------------------------------------------------------------------------- partition
    def _close_frame(self, st: dict) -> None:
        snaps, events = st["snaps"], st["events"]
        pkg = self.reader.pkg_channel
        segs: List[Segment] = []
        cursor, prev_stage, seq = 0, None, 0

        def virtuals_at(pos: int):
            return [(n, s) for (p, n, s) in st["virtual"] if p == pos]

        for j in range(0, len(events), 2):
            enter, exit_ = events[j], events[j + 1]
            name = enter[1]
            gap_v = virtuals_at(j)
            segs.append(Segment(seq, "gap", f"gap:{prev_stage or 'frame_start'}->{name}", prev_stage, name,
                                E.delta(snaps[cursor], snaps[enter[2]], pkg), None, gap_v))
            seq += 1
            nested = [(n, s) for (pj, n, s) in st["nested"] if pj == j]
            segs.append(Segment(seq, "stage", name, prev_stage, name, E.delta(snaps[enter[2]], snaps[exit_[2]], pkg),
                                st["stage_seconds"].get(j), [], nested))
            seq += 1
            cursor, prev_stage = exit_[2], name
        gap_v = virtuals_at(len(events))
        last = len(snaps) - 1
        segs.append(Segment(seq, "gap", f"gap:{prev_stage or 'frame_start'}->frame_end", prev_stage, None,
                            E.delta(snaps[cursor], snaps[last], pkg), None, gap_v))
        fe = FrameEnergy(self._ordinal, st["idx"], st["ftype"], st["dir"], st["phase"], dict(self.context),
                         snaps, segs, E.delta(snaps[0], snaps[last], pkg), self.reader.origin)
        self._ordinal += 1
        self.energy_frames.append(fe)

    def overhead_summary(self) -> dict:
        """Coût de l'instrumentation : nombre d'instantanés et latence cumulée (diagnostic)."""
        lat = list(self.reader.latencies)
        return {"n_snapshots": self.reader.n_snapshots, "n_frames": len(self.energy_frames),
                "latency_total_s": sum(lat), "latency_median_s": sorted(lat)[len(lat) // 2] if lat else float("nan"),
                "latency_max_s": max(lat) if lat else float("nan")}


# ----------------------------------------------------------------------------------------------- spécifications
@dataclass(frozen=True)
class ComponentSpec:
    component: str
    branch: str                # "I", "M" (mouvement), "R" (résiduel) ou "-"
    pipeline_stage: str        # preprocessing | encoding | decoding | bitstream_io | postprocessing
    description: str
    code_ref: str
    kind: str = "stage"        # "stage" | "io"


@dataclass(frozen=True)
class BlockSpec:
    """Intervalle entre deux stages contenant une boucle entrelacée dont les sous-opérations sont chronométrées par des
    accumulateurs (`prof.add`) : TEMPS séparés, énergie du bloc entier SEULEMENT."""
    component: str
    branch: str
    pipeline_stage: str
    description: str
    code_ref: str
    subops: Tuple[Tuple[str, str], ...]        # (nom de sous-opération, nom de l'accumulateur du codec)


@dataclass(frozen=True)
class GroupSpec:
    """Groupe de composants d'une même branche : énergie = somme EXACTE des segments contigus entre le premier et le dernier
    (les intervalles intermédiaires sont inclus et comptés)."""
    name: str
    branch: str
    members: Tuple[str, ...]
    description: str


@dataclass
class CodecMapping:
    direction: str
    stages: Dict[str, ComponentSpec]
    blocks: List[BlockSpec]
    groups: List[GroupSpec]


IO_SPECS: Dict[str, ComponentSpec] = {
    "image_read": ComponentSpec("image_read", "-", "preprocessing", "lecture du fichier PNG",
                                "test_base_profiled.py / appelant : stage image_read", "io"),
    "image_decode_png": ComponentSpec("image_decode_png", "-", "preprocessing", "décodage PNG",
                                      "profiling.IO_STAGES", "io"),
    "preprocess_to_tensor": ComponentSpec("preprocess_to_tensor", "-", "preprocessing", "conversion en tenseur",
                                          "test_base_profiled.py / appelant : stage preprocess_to_tensor", "io"),
    "bitstream_write": ComponentSpec("bitstream_write", "-", "bitstream_io", "ajout de l'enregistrement au flux (mémoire)",
                                     "bitstream.BitstreamWriter.add_frame", "io"),
    "bitstream_read": ComponentSpec("bitstream_read", "-", "bitstream_io", "lecture de l'enregistrement du flux",
                                    "bitstream.BitstreamReader.next_frame", "io"),
    "image_write": ComponentSpec("image_write", "-", "postprocessing", "écriture du PNG reconstruit",
                                 "test_base_profiled._save_png", "io"),
}


# ----------------------------------------------------------------------------------------------- classification
@dataclass
class Classified:
    segment: Segment
    component: str
    branch: str
    kind: str                       # stage | io | block | unassigned_gap | unmapped_stage | unmapped_block
    pipeline_stage: str
    code_ref: str
    description: str
    subtimes: Dict[str, float] = field(default_factory=dict)
    unattributed_s: float = 0.0


def classify_frame(fe: FrameEnergy, mapping: CodecMapping) -> List[Classified]:
    out: List[Classified] = []
    for seg in fe.segments:
        if seg.kind == "stage":
            spec = mapping.stages.get(seg.name) or IO_SPECS.get(seg.name)
            if spec is None:
                out.append(Classified(seg, f"UNMAPPED:{seg.name}", "?", "unmapped_stage", "?", "", "stage absent de la table"))
            else:
                out.append(Classified(seg, spec.component, spec.branch, spec.kind, spec.pipeline_stage, spec.code_ref,
                                      spec.description))
            continue
        names = {n for n, _ in seg.virtual_adds}
        if not names:
            out.append(Classified(seg, "unassigned_gap", "-", "unassigned_gap", "-", "",
                                  "intervalle sans stage ni accumulateur : latence d'instrumentation + code intermédiaire"))
            continue
        hit = None
        for b in mapping.blocks:
            acc = {a for _, a in b.subops}
            if names & acc and names <= acc:
                hit = b
                break
        if hit is None:
            out.append(Classified(seg, "UNMAPPED_BLOCK:" + ",".join(sorted(names)), "?", "unmapped_block", "?", "",
                                  "accumulateurs non reconnus"))
            continue
        sub = {op: 0.0 for op, _ in hit.subops}
        rev = {a: op for op, a in hit.subops}
        for n, s in seg.virtual_adds:
            sub[rev[n]] += s
        out.append(Classified(seg, hit.component, hit.branch, "block", hit.pipeline_stage, hit.code_ref, hit.description,
                              sub, seg.delta.dt_perf_s - sum(sub.values())))
    return out


def _json(d) -> str:
    return json.dumps(d, ensure_ascii=False, sort_keys=True)


def _sum_noncontiguous(deltas: Sequence[E.CounterDelta]) -> E.CounterDelta:
    diag: Dict[str, int] = {}
    for d in deltas:
        for k, v in d.diag_d_pwh.items():
            diag[k] = diag.get(k, 0) + v
    flags = tuple(sorted({f for d in deltas for f in d.flags} | {"aggregate_of_noncontiguous_intervals"}))
    return E.CounterDelta(min(d.i0 for d in deltas), max(d.i1 for d in deltas), sum(d.d_pwh for d in deltas),
                          sum(d.d_hns for d in deltas), sum(d.dt_perf_s for d in deltas), deltas[0].latency_a_s,
                          deltas[-1].latency_b_s, diag, flags)


def component_rows(fe: FrameEnergy, mapping: CodecMapping, *, baseline: Optional[E.IdleBaseline] = None,
                   resolution: Optional[E.ResolutionModel] = None, ram: Optional[E.RamModel] = None,
                   validation_status: str = E.VALIDATION_DEFAULT, extra: Optional[dict] = None) -> List[dict]:
    """Lignes de résultats pour UNE image : composants (segments de stage et blocs), sous-opérations (TEMPS seulement),
    intervalles non attribués (agrégés), groupes contigus, et ligne de l'image entière avec contrôle de partition."""
    cls = classify_frame(fe, mapping)
    ctx = dict(fe.context)
    if extra:
        ctx.update(extra)
    common = dict(ctx, frame_ordinal=fe.ordinal, frame_idx=fe.idx, frame_type=fe.ftype, direction=fe.direction,
                  phase=fe.phase)
    kw = dict(origin=fe.origin, baseline=baseline, resolution=resolution, ram=ram, validation_status=validation_status)
    rows: List[dict] = []
    gap_deltas: List[E.CounterDelta] = []
    gap_dt_perf = 0.0
    for c in cls:
        s = c.segment
        if c.kind == "unassigned_gap":
            gap_deltas.append(s.delta)
            gap_dt_perf += s.delta.dt_perf_s
            continue
        row = dict(common, seq=s.seq, row_kind=c.kind, branch=c.branch, component=c.component,
                   pipeline_stage=c.pipeline_stage, segment_name=s.name, prev_stage=s.prev_stage, next_stage=s.next_stage,
                   code_ref=c.code_ref, description=c.description, time_profiler_s=s.time_profiler_s,
                   nested_stages_json=_json(s.nested) if s.nested else "")
        row.update(E.describe_energy(s.delta, **kw))
        if c.kind == "block":
            row["subtimes_json"] = _json(c.subtimes)
            row["unattributed_s"] = c.unattributed_s
            row["time_profiler_s"] = sum(c.subtimes.values())      # somme des accumulateurs (chronométrés)
            rows.append(row)
            for op, t in c.subtimes.items():                       # sous-opérations : TEMPS SEULEMENT
                rows.append(dict(common, seq=s.seq, row_kind="subop_time_only", branch=c.branch,
                                 component=f"{c.component}.{op}", pipeline_stage=c.pipeline_stage, segment_name=s.name,
                                 time_profiler_s=t, energy_resolution_status="not_attributed_interleaved",
                                 energy_class="not_attributed_interleaved", energy_reportable=False,
                                 energy_cpu_pkg_gross_j=None, energy_cpu_pkg_net_j=None, energy_ram_modelled_j=None,
                                 data_origin=fe.origin, validation_status=validation_status,
                                 description="sous-opération entrelacée : temps chronométré, énergie non attribuée"))
        else:
            rows.append(row)
    if gap_deltas:
        agg = _sum_noncontiguous(gap_deltas)
        row = dict(common, seq=-1, row_kind="unassigned_gap_total", branch="-", component="unassigned_gaps",
                   pipeline_stage="-", segment_name=f"{len(gap_deltas)} intervalles", n_intervals=len(gap_deltas),
                   time_profiler_s=gap_dt_perf, description="intervalles non attribués (latence d'instrumentation + glue)")
        row.update(E.describe_energy(agg, **kw))
        if resolution is not None and resolution.ch is not None and resolution.rel_tolerance is not None:
            # Ne pas remplacer une mesure invalide par un statut de résolution.
            if agg.ok and agg.d_hns > 0:
                us = [
                    resolution.uncertainty_j(d.e_pkg_j, d.dt_emi_s)
                    for d in gap_deltas
                ]

                # Une incertitude inconnue ne doit jamais être considérée comme zéro.
                if any(u is None for u in us):
                    row["energy_u_j"] = None
                    row["energy_u_rel"] = None
                    row["energy_resolution_status"] = E.ST_PENDING
                    row["energy_reportable"] = False

                    prefix = (
                        "simulated_"
                        if str(row.get("energy_class", "")).startswith("simulated_")
                        else ""
                    )
                    row["energy_class"] = prefix + "pending_characterisation"

                else:
                    u = math.sqrt(sum(x * x for x in us))
                    u_rel = u / abs(agg.e_pkg_j) if agg.e_pkg_j else float("inf")

                    row["energy_u_j"] = u
                    row["energy_u_rel"] = u_rel
                    row["energy_resolution_status"] = (
                        E.ST_RESOLVED
                        if u_rel <= resolution.rel_tolerance
                        else E.ST_UNRESOLVED
                    )
                    row["energy_reportable"] = (
                        row["energy_resolution_status"] == E.ST_RESOLVED
                    )
        rows.append(row)
    # groupes
    by_branch_comp: Dict[Tuple[str, str], Classified] = {}
    for c in cls:
        if c.kind in ("stage", "block"):
            by_branch_comp[(c.branch, c.component)] = c
    for g in mapping.groups:
        members = [by_branch_comp.get((g.branch, m)) for m in g.members]
        if any(m is None for m in members):
            continue
        s0 = min(m.segment.seq for m in members)
        s1 = max(m.segment.seq for m in members)
        parts = [fe.segments[i].delta for i in range(s0, s1 + 1)]
        merged = E.merge_deltas(parts)
        row = dict(common, seq=s0, row_kind="group", branch=g.branch, component=g.name, pipeline_stage=members[0].pipeline_stage,
                   segment_name=f"seq {s0}..{s1}", description=g.description, members_json=_json(list(g.members)),
                   n_gaps_included=sum(1 for i in range(s0, s1 + 1) if fe.segments[i].kind == "gap"),
                   time_profiler_s=sum((m.segment.time_profiler_s or 0.0) + (sum(m.subtimes.values()) if m.kind == "block" else 0.0)
                                       for m in members))
        row.update(E.describe_energy(merged, **kw))
        rows.append(row)
    # image entière + contrôle de partition
    chk = fe.check()
    stage_block_pwh = sum(c.segment.delta.d_pwh for c in cls if c.kind in ("stage", "io", "block"))
    unassigned_pwh = sum(c.segment.delta.d_pwh for c in cls if c.kind == "unassigned_gap")
    unmapped = [c.component for c in cls if c.kind.startswith("unmapped")]
    row = dict(common, seq=-2, row_kind="frame_total", branch="-", component="__frame__", pipeline_stage="-",
               segment_name="image entière", n_segments=len(fe.segments), partition_exact=chk["exact"],
               partition_error_pwh=chk["error_pwh"], partition_error_hns=chk["error_hns"],
               assigned_energy_fraction=(stage_block_pwh / fe.total.d_pwh) if fe.total.d_pwh else float("nan"),
               unassigned_energy_fraction=(unassigned_pwh / fe.total.d_pwh) if fe.total.d_pwh else float("nan"),
               n_unmapped=len(unmapped), unmapped_json=_json(unmapped), time_profiler_s=None)
    row.update(E.describe_energy(fe.total, **kw))
    rows.append(row)
    return rows
