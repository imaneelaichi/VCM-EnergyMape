#!/usr/bin/env python

# -*- coding: utf-8 -*-

r"""

experiment3_frame_components_v61_integrated.py -- VCM-EnergyMap, expÃ©rience 3 (moteur Ã©nergÃ©tique V6.1).



IntÃ©gration de la configuration et du protocole expÃ©rimental issus de V5.1 avec le moteur de profilage Ã©nergÃ©tique V6.1.



MÃ‰THODOLOGIE Ã‰NERGÃ‰TIQUE V6.1

- Mesure de l'Ã©nergie brute CPU Package via Windows EMI.

- Canal attendu : RAPL_Package0_PKG.

- Ã‰nergie exprimÃ©e en joules (J).

- Partition temporelle de l'Ã©nergie mesurÃ©e entre les fenÃªtres des composants.

- VÃ©rification de l'exactitude de la partition par frame.

- Ã‰nergie des composants attribuÃ©e selon leurs fenÃªtres de mesure.

- Les intervalles non attribuÃ©s sont conservÃ©s comme unassigned_gap_total.

- Aucune soustraction de consommation au repos.

- Aucune estimation Ã©nergÃ©tique RAM ou Ã©nergie nette.

- Les lignes de temps seul ne sont pas incluses dans les sommes d'Ã©nergie.

- La rÃ©solution du compteur doit Ãªtre caractÃ©risÃ©e avant toute affirmation sur la fiabilitÃ© mÃ©trologique.



PÃ‰RIMÃˆTRE EXPÃ‰RIMENTAL

- Base Layer uniquement.

- Codec, architecture et checkpoints inchangÃ©s.

- Profilage des opÃ©rations d'encodage et de dÃ©codage I/P.

- Mesure des temps de prÃ©traitement, encodage, dÃ©codage, bitstream et post-traitement.

- Analyse de la taille du bitstream, du bpp et du dÃ©bit.

- Conservation des mesures par frame, composant, type et rÃ©pÃ©tition.

- Aucune optimisation ni rÃ©entraÃ®nement du codec.



CONFIGURATION

Une configuration expÃ©rimentale est chargÃ©e depuis experiment_config_v51.yaml via exp_config_v51.py. Cette couche de configuration V5.1 est conservÃ©e ; elle ne reprÃ©sente pas le moteur Ã©nergÃ©tique utilisÃ©.



ACTIONS

  --list                          expÃ©riences dÃ©finies dans le YAML

  --id C1 | --ids C1,C2           validation statique

  --deep                          inspection approfondie des checkpoints

  --probe                         essai rÃ©el du codec sur quelques images

  --run --id C1                   exÃ©cution individuelle

  --batch --ids C1,C2,C3,C4       validation du lot puis exÃ©cution successive

  --check_energy                  test de collecte Ã©nergÃ©tique seule



SORTIES

Chaque configuration Ã©crit dans un rÃ©pertoire de rÃ©sultats dÃ©diÃ©. Les rÃ©sultats existants ne doivent jamais Ãªtre Ã©crasÃ©s ni supprimÃ©s.



DÃ‰PENDANCES

- exp_config_v51.py : configuration expÃ©rimentale hÃ©ritÃ©e de V5.1.

- v6_energy_v61.py : mesure Ã©nergÃ©tique V6.1.

- v6_profiling.py : profilage temporel et partition Ã©nergÃ©tique.

- v6_encoder_profiler.py et v6_decoder_profiler.py : dÃ©composition des opÃ©rations.

- test_base_profiled.py, base_codec.py, bitstream.py et dÃ©pendances du projet VCM.



RÃˆGLE DE SÃ‰CURITÃ‰

Sans demande explicite d'exÃ©cution, seules les vÃ©rifications statiques sont autorisÃ©es.

"""

from __future__ import annotations



import argparse

import csv

import hashlib

import importlib.metadata as imd

import importlib.util

import inspect

import json

import math

import os

import platform

import subprocess

import sys

import tempfile

import time

import traceback

from collections import defaultdict

from pathlib import Path



ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

NAN = float("nan")

VERSION = "v61"

RUN_NAME_DEFAULT = "exp3_v61_RAPL_10rep"

import exp_config_v51 as xc





REQUIRED = [

    "test_base_profiled.py",

    "v6_energy_v61.py",

    "v6_profiling.py",

    "v6_encoder_profiler.py",

    "v6_decoder_profiler.py",

    "profiling.py",

    "base_codec.py",

    "bitstream.py",

    "entropy_codec.py",

]

MIN_FINAL_REPEATS = 8



# --------------------------------------------------------------------------------------

# Groupes de composants (noms d'etapes verifies dans base_codec.py et entropy_codec.py)

#   base_codec.py   : align, crop_clamp, motion_estimation, motion_prediction, motion_compensation,

#                     {I,M,R}_{analysis,hyper_analysis,cond_net,synthesis}

#   entropy_codec.py: {tag}_quantize, {tag}_pmf, {tag}_rangecode, {tag}_rangedecode,

#                     {tag}_dequantize, {tag}_context_net      (tag = I_z, I_y, M_z, M_y, R_z, R_y)

#   profiling.IO_STAGES : image_read, image_write, bitstream_write, bitstream_read, ...

# Toutes ces etapes sont des FEUILLES (aucun `with stage` n'en contient un autre) ; les temps

# internes de la boucle autoregressive (context_net, pmf, rangecode) sont cumules par prof.add().

# --------------------------------------------------------------------------------------

GROUPS = [

    ("motion_estimation", "Estimation de mouvement (PWC-Net)"),

    ("motion_prediction", "PrÃ©diction de mouvement (MWNet)"),

    ("motion_compensation", "Compensation de mouvement (warp + MCNet)"),

    ("analysis", "RÃ©seaux d'analyse (analysis + hyper-analysis)"),

    ("synthesis", "RÃ©seau de synthÃ¨se"),

    ("cond_net", "RÃ©seau conditionnel"),

    ("align_crop", "Alignement + recadrage/clamp"),

    ("quantization", "Quantification"),

    ("pmf", "PMF (Ã©valuation des probabilitÃ©s)"),

    ("context_net", "RÃ©seau de contexte"),

    ("entropy_coding", "Codage entropique (range coder)"),

    ("preprocess", "PrÃ©traitement (lecture PNG + conversion tenseur)"),

    ("bitstream_io", "Flux binaire (en mÃ©moire)"),

    ("postprocess", "Post-traitement (Ã©criture PNG reconstruit)"),

    ("io", "Autres entrÃ©es / sorties"),

    ("uninstrumented", "Non instrumentÃ© (reste)"),

]

GROUP_LABEL = dict(GROUPS)

GROUP_KEYS = [g for g, _ in GROUPS]

GROUP_SHORT = {"motion_estimation": "Estim. mouvement", "motion_prediction": "PrÃ©d. mouvement",

               "motion_compensation": "Comp. mouvement", "analysis": "Analyse", "synthesis": "SynthÃ¨se",

               "cond_net": "RÃ©seau cond.", "align_crop": "Align./recadrage", "quantization": "Quantification",

               "pmf": "PMF", "context_net": "Contexte", "entropy_coding": "Codage entropique",

               "preprocess": "PrÃ©traitement", "bitstream_io": "Flux binaire", "postprocess": "Post-traitement",

               "io": "Autres E/S", "uninstrumented": "Non instrumentÃ©"}

STAGE_IO_GROUP = {"image_read": "preprocess", "preprocess_to_tensor": "preprocess", "bitstream_write": "bitstream_io",

                  "bitstream_read": "bitstream_io", "image_write": "postprocess"}

_EXACT = {"motion_estimation": "motion_estimation", "motion_prediction": "motion_prediction",

          "motion_compensation": "motion_compensation", "align": "align_crop", "crop_clamp": "align_crop"}

_SUFFIX = [("_context_net", "context_net"), ("_hyper_analysis", "analysis"), ("_analysis", "analysis"),

           ("_cond_net", "cond_net"), ("_synthesis", "synthesis"), ("_quantize", "quantization"),

           ("_dequantize", "quantization"), ("_pmf", "pmf"), ("_rangecode", "entropy_coding"),

           ("_rangedecode", "entropy_coding")]



# V6.1 : temps mesurÃ©s et Ã©nergie CPU Package brute uniquement

FRAME_KEYS = [

    "time_task_s",

    "time_profiler_s",

    "time_codec_call_s",

    "time_emi_s",

    "time_perf_s",

    "energy_cpu_pkg_gross_j",

    "power_cpu_pkg_avg_w",

    "energy_u_j",

    "energy_u_rel",

    "assigned_energy_fraction",

    "unassigned_energy_fraction",

    "partition_error_pwh",

    "partition_error_hns",

]



TYPE_KEYS = [

    "time_task_s",

    "time_profiler_s",

    "time_codec_call_s",

    "time_emi_s",

    "time_perf_s",

    "energy_cpu_pkg_gross_j",

    "power_cpu_pkg_avg_w",

    "energy_u_j",

    "energy_u_rel",

]



# Les lignes de sous-opÃ©rations restent des mesures temporelles uniquement.

TIME_SPLIT_KEYS = [

    "time_preprocess_s",

    "time_encode_s",

    "time_decode_s",

    "time_bitstream_s",

    "time_postprocess_s",

    "time_other_residual_s",

]



BITRATE_KEYS = [

    "bits_payload",

    "bpp_payload",

    "bitrate_payload_bps",

    "bits_record",

    "bpp_frame",

    "bitrate_record_bps",

]



FRAME_KEYS = FRAME_KEYS + TIME_SPLIT_KEYS + BITRATE_KEYS

TYPE_KEYS = TYPE_KEYS + TIME_SPLIT_KEYS + BITRATE_KEYS



# Aucune Ã©nergie de composant estimÃ©e par partage temporel en V6.1.

COMP_ENERGY_KEYS = ["energy_cpu_pkg_gross_j", "energy_u_j"]







def bitrate_metrics(payload_bytes, record_bytes, pix, fps, fps_assumed=False):

    """DÃ©bit d'UNE image. bits_payload = 8 x octets du payload codÃ© ; bits_record = 8 x octets de l'enregistrement du flux

    (payload + cadrage ; connu Ã  l'encodage seulement, NaN au dÃ©codage). bpp = bits / pixels ; bit/s = bits x fps

    (dÃ©bit Ã‰QUIVALENT si des images de ce type se succÃ©daient Ã  la cadence fps ; pas un dÃ©bit mesurÃ© en temps rÃ©el)."""

    ok = isnum(fps) and fps > 0 and pix > 0



    def bits(b):

        return 8.0 * b if isnum(b) else NAN

    bp, br = bits(payload_bytes), bits(record_bytes)

    return {"fps": fps, "fps_assumed": bool(fps_assumed), "bits_payload": bp,

            "bpp_payload": bp / pix if ok and isnum(bp) else NAN,

            "bitrate_payload_bps": bp * fps if ok and isnum(bp) else NAN,

            "bits_record": br, "bpp_frame": br / pix if ok and isnum(br) else NAN,

            "bitrate_record_bps": br * fps if ok and isnum(br) else NAN}





def sequence_bitrate(file_bytes, payload_bytes_sum, record_bytes_sum, n_frames, pix, fps):

    """DÃ©bit de la SÃ‰QUENCE : bits totaux / durÃ©e vidÃ©o (n_frames / fps). file = fichier .vcmb complet (en-tÃªte inclus)."""

    if not (isnum(fps) and fps > 0 and n_frames > 0 and pix > 0):

        return {k: NAN for k in ("fps", "sequence_duration_s", "bitrate_file_bps", "bitrate_payload_bps",

                                 "bitrate_record_bps", "bpp_file_mean", "bpp_payload_mean")}

    dur = n_frames / fps



    def r(b, div):

        return 8.0 * b / div if isnum(b) else NAN

    return {"fps": fps, "sequence_duration_s": dur, "bitrate_file_bps": r(file_bytes, dur),

            "bitrate_payload_bps": r(payload_bytes_sum, dur), "bitrate_record_bps": r(record_bytes_sum, dur),

            "bpp_file_mean": r(file_bytes, n_frames * pix), "bpp_payload_mean": r(payload_bytes_sum, n_frames * pix)}





def stage_group(name, io_stages):

    """(groupe, reconnu). Une etape inconnue est comptee 'non instrumente' ET signalee."""

    if name in STAGE_IO_GROUP:

        return STAGE_IO_GROUP[name], True

    if name in io_stages:

        return "io", True

    if name in _EXACT:

        return _EXACT[name], True

    for suf, g in _SUFFIX:

        if name.endswith(suf):

            return g, True

    return "uninstrumented", False





# --------------------------------------------------------------------------------------

# utilitaires

# --------------------------------------------------------------------------------------

def isnum(x):

    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)





def agg(v):

    """n, moyenne, ecart-type (n-1), min, max, CV = std/|moyenne| (NaN si non defini)."""

    v = [x for x in v if isnum(x)]

    if not v:

        return {"n": 0, "mean": NAN, "std": NAN, "min": NAN, "max": NAN, "cv": NAN}

    m = sum(v) / len(v)

    sd = math.sqrt(sum((a - m) ** 2 for a in v) / (len(v) - 1)) if len(v) > 1 else NAN

    cv = sd / abs(m) if isnum(sd) and m != 0 else NAN

    return {"n": len(v), "mean": m, "std": sd, "min": min(v), "max": max(v), "cv": cv}





def mean_std(v):

    s = agg(v)

    return s["mean"], s["std"]





def flat(prefix, s):

    return {f"{prefix}_{k}": s[k] for k in ("mean", "std", "min", "max", "cv")}





def jsonable(o):

    if isinstance(o, float) and not math.isfinite(o):

        return None

    if isinstance(o, dict):

        return {str(k): jsonable(v) for k, v in o.items()}

    if isinstance(o, (list, tuple, set)):

        return [jsonable(v) for v in o]

    if isinstance(o, Path):

        return str(o)

    if isinstance(o, (int, float, str, bool)) or o is None:

        return o

    return str(o)





def dump_json(path, obj):

    tmp = str(path) + ".tmp"

    with open(tmp, "w", encoding="utf-8") as f:

        json.dump(jsonable(obj), f, indent=2, ensure_ascii=False)

    os.replace(tmp, path)





def hms(s):

    s = int(max(0, s))

    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"





def fmt(v, d=3):

    return "n/a" if not isnum(v) else f"{v:.{d}f}"





def pm(m, sd, d=3):

    return f"{fmt(m, d)} Â± {fmt(sd, d)}" if isnum(sd) else f"{fmt(m, d)}"





def sha256_file(path, chunk=1 << 20):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for b in iter(lambda: f.read(chunk), b""):

            h.update(b)

    return h.hexdigest()





def write_csv(path, rows, fields=None):

    if not rows:

        return

    fields = fields or list(rows[0].keys())

    with open(path, "w", newline="", encoding="utf-8") as f:

        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")

        w.writeheader()

        w.writerows(rows)





class CsvSink:

    """Ajout progressif (une ligne par image) puis reecriture atomique apres validation."""



    def __init__(self, path):

        self.path = Path(path)

        self.fields = None



    def append(self, rows):

        if not rows:

            return

        if self.fields is None:

            self.fields = list(rows[0].keys())

        new = not self.path.exists()

        with open(self.path, "a", newline="", encoding="utf-8") as f:

            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")

            if new:

                w.writeheader()

            w.writerows(rows)



    def rewrite(self, rows):

        if not rows:

            return True

        tmp = str(self.path) + ".tmp"

        try:

            write_csv(tmp, rows, self.fields)

            os.replace(tmp, self.path)

            return True

        except OSError:

            return False





class Log:

    def __init__(self):

        self.path = None



    def __call__(self, msg=""):

        line = f"[{time.strftime('%H:%M:%S')}] {msg}"

        print(line, flush=True)

        if self.path:

            with open(self.path, "a", encoding="utf-8") as f:

                f.write(line + "\n")





log = Log()





def pkg_version(name):

    try:

        return imd.version(name)

    except Exception:

        return None



# --------------------------------------------------------------------------------------

# verifications d'API (signatures reelles) et de l'environnement

# --------------------------------------------------------------------------------------

def load_modules():

    """Charge le codec et les modules de mesure energetique V6.1."""

    import torch

    import test_base_profiled as tbp

    from base_codec import BaseLayerCodec

    from bitstream import BitstreamReader, BitstreamWriter, SequenceHeader



    import v6_energy_v61 as E

    from v6_profiling import V6Profiler

    from v6_encoder_profiler import build_encoder_mapping, encoder_rows

    from v6_decoder_profiler import build_decoder_mapping, decoder_rows

    from profiling import IO_STAGES, Profiler



    return dict(

        torch=torch,

        tbp=tbp,

        BaseLayerCodec=BaseLayerCodec,

        BitstreamReader=BitstreamReader,

        BitstreamWriter=BitstreamWriter,

        SequenceHeader=SequenceHeader,

        E=E,

        EnergyReader=E.EnergyReader,

        WindowsEmiBackend=E.WindowsEmiBackend,

        V6Profiler=V6Profiler,

        build_encoder_mapping=build_encoder_mapping,

        encoder_rows=encoder_rows,

        build_decoder_mapping=build_decoder_mapping,

        decoder_rows=decoder_rows,

        IO_STAGES=IO_STAGES,

        Profiler=Profiler,

    )





def check_api(M):

    """Verifie les API du codec et du systeme energetique V6.1."""

    problems = []



    def params(fn):

        ps = list(inspect.signature(fn).parameters)

        return ps[1:] if ps and ps[0] == "self" else ps



    def need(cls, name, expected):

        fn = getattr(cls, name, None)

        if fn is None:

            problems.append(f"{cls.__name__}.{name} introuvable")

            return

        got = params(fn)

        if got[:len(expected)] != expected:

            problems.append(

                f"{cls.__name__}.{name}{tuple(got)} != attendu {tuple(expected)}"

            )



    need(M["BaseLayerCodec"], "encode_frame", ["x", "idx", "gop", "prof"])

    need(M["BaseLayerCodec"], "decode_frame",

         ["payload", "ranges", "idx", "gop", "shapes", "hw", "prof"])

    need(M["BaseLayerCodec"], "reset_sequence", [])

    need(M["BaseLayerCodec"], "load_checkpoint", ["path"])

    need(M["BitstreamWriter"], "add_frame", ["payload", "ranges"])

    need(M["BitstreamWriter"], "close", [])

    need(M["BitstreamReader"], "next_frame", [])

    need(M["BitstreamReader"], "close", [])



    need(M["Profiler"], "frame", ["idx", "ftype", "direction"])

    need(M["Profiler"], "stage", ["name"])

    need(M["Profiler"], "phase", ["name"])

    need(M["Profiler"], "export", ["prefix"])



    need(M["V6Profiler"], "frame", ["idx", "ftype", "direction"])

    need(M["V6Profiler"], "stage", ["name"])

    need(M["V6Profiler"], "add", ["name", "seconds"])

    need(M["EnergyReader"], "__init__", ["backend"])

    need(M["EnergyReader"], "snapshot", [])

    need(M["WindowsEmiBackend"], "__init__", ["pkg_channel"])



    E = M["E"]

    for fn in ("delta", "merge_deltas", "verify_partition", "describe_energy"):

        if not callable(getattr(E, fn, None)):

            problems.append(f"v6_energy_v61.{fn} introuvable")



    for key in ("build_encoder_mapping", "encoder_rows",

                "build_decoder_mapping", "decoder_rows"):

        if not callable(M.get(key)):

            problems.append(f"{key} introuvable")



    fields = getattr(M["SequenceHeader"], "__dataclass_fields__", {})

    for f in ("width", "height", "n_frames", "gop", "ckpt_id",

              "closed_gop", "shapes"):

        if f not in fields:

            problems.append(f"SequenceHeader.{f} introuvable")



    for fn in ("_frame_path", "_save_png", "_env_meta"):

        if not callable(getattr(M["tbp"], fn, None)):

            problems.append(f"test_base_profiled.{fn} introuvable")



    return problems





def find_concurrent_codecarbon():

    """Cherche (lecture seule) d'autres processus Python lies a CodeCarbon / aux experiences et des fichiers de verrou."""

    found = {"processes": [], "lock_files": [], "psutil": importlib.util.find_spec("psutil") is not None}

    if found["psutil"]:

        import psutil

        me = os.getpid()

        for p in psutil.process_iter(["pid", "name", "cmdline"]):

            try:

                if p.info["pid"] == me or str(p.info["pid"]) == os.environ.get("VCM_BATCH_PARENT"):

                    continue

                cmd = " ".join(p.info.get("cmdline") or [])

                if "python" in (p.info.get("name") or "").lower() and any(

                        s in cmd.lower() for s in ("codecarbon", "experiment3", "run_vcm_energymap", "energy_")):

                    found["processes"].append({"pid": p.info["pid"], "cmd": cmd[:200]})

            except Exception:

                continue

    try:

        for f in Path(tempfile.gettempdir()).iterdir():

            if "codecarbon" in f.name.lower():

                found["lock_files"].append(str(f))

    except Exception:

        pass

    return found





def collect_machine_metadata(a):

    md = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),

          "processor": platform.processor(), "os_cpu_count_logical": os.cpu_count(),

          "versions": {p: pkg_version(p) for p in ("torch", "torchvision", "numpy", "codecarbon", "constriction",

                                                   "matplotlib", "Pillow", "psutil")},

          "argv": sys.argv[1:], "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    if hasattr(sys, "getwindowsversion"):

        v = sys.getwindowsversion()

        md["windows_build"] = v.build

        md["windows_major_label"] = "Windows 11 (build >= 22000)" if v.build >= 22000 else "Windows 10 ou antÃ©rieur"

    if importlib.util.find_spec("psutil") is not None:

        import psutil

        try:

            md["cpu_cores_physical"] = psutil.cpu_count(logical=False)

            md["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 2)

            fr = psutil.cpu_freq()

            md["cpu_freq_mhz"] = {"current": fr.current, "max": fr.max} if fr else None

            bat = psutil.sensors_battery()

            md["battery"] = {"percent": bat.percent, "power_plugged": bat.power_plugged} if bat else None

        except Exception as e:

            md["psutil_error"] = str(e)

    if os.name == "nt":

        try:

            r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10)

            md["power_scheme"] = r.stdout.strip()

        except Exception as e:

            md["power_scheme"] = f"indisponible ({e})"

    return md





def collect_repro_metadata(a, gop):

    """Tout ce qui permet de refaire l'experience : empreintes des scripts, du checkpoint et des images d'entree,

    commit git, paquets Python, ligne de commande, variables d'environnement de threads."""

    def sh(p):

        try:

            return sha256_file(p)

        except Exception:

            return None

    ck = Path(a.checkpoint_file)

    d = {"command_line": " ".join([sys.executable] + sys.argv),

         "scripts_sha256": {f: sh(ROOT / f) for f in sorted(set(REQUIRED + [Path(__file__).name]))},

         "checkpoint": str(ck), "checkpoint_sha256": sh(ck),

         "input_frames_sha256": {f"{a.prefix}{a.start_index + i:03d}.png":

                                 sh(os.path.join(a.inp_path, f"{a.prefix}{a.start_index + i:03d}.png"))

                                 for i in range(a.no_frames)},

         "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},

         "protocol": {

            "energy_method": "V6.1 Windows EMI - CPU Package gross",

            "energy_channel": "RAPL_Package0_PKG",

            "energy_baseline_subtraction": False,

            "ram_energy_modelled": False,

            "component_energy_method": "V6.1 temporal window partition",

            "layer": "base",

            "checkpoint": a.checkpoint_name,

            "checkpoint_id": a.checkpoint,

            "resolution": f"{a.width}x{a.height}",

            "no_frames": a.no_frames,

            "gop": gop,

            "repeats": a.repeats,

            "closed_gop": a.closed_gop,

            "threads": a.threads,

            "warmup_frames": a.warmup_frames,

            "cooldown": a.cooldown,}}

    try:

        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)

        d["git_commit"] = r.stdout.strip() or None

        r = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10)

        d["git_dirty"] = bool(r.stdout.strip())

    except Exception:

        d["git_commit"] = None

    try:

        d["python_packages"] = {(x.metadata["Name"] or "?"): x.version for x in imd.distributions()}

    except Exception:

        d["python_packages"] = None

    return d





# --------------------------------------------------------------------------------------

# l'experience

# --------------------------------------------------------------------------------------

class Experiment:

    def __init__(self, a, M, out_dir: Path):

        self.a, self.M, self.out = a, M, out_dir

        self.k = a.checkpoint



        # Un seul lecteur matÃ©riel partagÃ© par encodeur et dÃ©codeur.

        self.energy_reader = M["EnergyReader"](

            M["WindowsEmiBackend"]()

        )

        self.frames_rows, self.comp_rows, self.rep_rows = [], [], []

        self.warnings, self.errors = [], []

        self.validation = {}

        self.t0_run = time.perf_counter()

        self.sink_frames = CsvSink(out_dir / "frame_measurements.csv")

        self.sink_comp = CsvSink(out_dir / "component_time_energy.csv")

        self.sink_yolo = CsvSink(out_dir / "metrics" / "yolo_energy_measurements.csv")

        self.yolo_model = None

        self.yolo_enabled = False

        self.yolo_error = None

        self.yolo_rows = []

        self.yolo_letterbox = None

        self.yolo_nms = None

        self.yolo_torch = None

        self.yolo_np = None

        self.yolo_image = None

        self.yolo_weights = None

        self.type_check = defaultdict(int)

        self.partial = {}



    def warn(self, msg):

        if msg not in self.warnings:

            self.warnings.append(msg)

            log(f"[AVERTISSEMENT] {msg}")



    

    # ---------- init + warm-up (HORS mesure)



    def init_yolo(self):

        """Charge YOLO avec les parametres YAML ; echec bloquant."""

        try:

            import sys

            import torch

            import numpy as np

            from PIL import Image



            cfg = self.a.detector

            weights = Path(self.a.detector_weights_path)

            imgsz = int(cfg["imgsz"])

            conf = float(cfg["conf_threshold"])

            iou = float(cfg["iou_threshold"])

            classes = cfg.get("classes")

            device_name = str(cfg.get("device", "cpu"))



            if cfg.get("name") != "yolo":

                raise ValueError(

                    f"Detecteur non pris en charge : {cfg.get('name')!r}"

                )

            if not weights.is_file():

                raise FileNotFoundError(f"Poids YOLO absents : {weights}")

            if imgsz <= 0:

                raise ValueError(f"imgsz invalide : {imgsz}")

            if not (0.0 < conf < 1.0 and 0.0 < iou < 1.0):

                raise ValueError(

                    f"Seuils YOLO invalides : conf={conf}, iou={iou}"

                )



            root = Path(__file__).resolve().parent

            root_s = str(root)

            if root_s not in sys.path:

                sys.path.insert(0, root_s)



            from models.common import DetectMultiBackend

            from utils.augmentations import letterbox

            from utils.general import non_max_suppression



            self.yolo_torch = torch

            self.yolo_np = np

            self.yolo_image = Image

            self.yolo_letterbox = letterbox

            self.yolo_nms = non_max_suppression

            self.yolo_weights = str(weights.resolve())

            self.yolo_imgsz = imgsz

            self.yolo_conf = conf

            self.yolo_iou = iou

            self.yolo_classes = classes

            self.yolo_device = device_name



            device = torch.device(device_name)

            self.yolo_model = DetectMultiBackend(

                weights=str(weights),

                device=device,

                dnn=False,

                fp16=False

            )

            self.yolo_model.eval()



            # Warm-up hors mesure energetique.

            dummy = torch.zeros(

                (1, 3, imgsz, imgsz), dtype=torch.float32, device=device

            )

            with torch.inference_mode():

                pred = self.yolo_model(dummy)

                if isinstance(pred, (tuple, list)):

                    pred = pred[0]

                non_max_suppression(

                    pred, conf, iou, classes=classes

                )



            self.yolo_enabled = True

            log(

                f"YOLO charge : {weights.name} ({device_name}), "

                f"imgsz={imgsz}, conf={conf}, iou={iou}, "

                f"classes={classes}; warm-up hors mesure"

            )



        except Exception as exc:

            self.yolo_model = None

            self.yolo_enabled = False

            self.yolo_error = repr(exc)

            raise RuntimeError(

                f"Initialisation YOLO obligatoire impossible : {self.yolo_error}"

            ) from exc



    def _measure_yolo_mode(self, rep, mode, paths):

        """Mesure l'inference YOLO seule, preprocessing exclu de la fenetre EMI."""

        a = self.a

        row = {

            "config_id": a.config_id,

            "checkpoint": a.checkpoint_name,

            "gop": a.gop,

            "resolution": f"{self.W}x{self.H}",

            "repeat": rep,

            "mode": mode,

            "n_images": len(paths),

            "detections": None,

            "duration_s": float("nan"),

            "dt_perf_s": float("nan"),

            "dt_emi_s": float("nan"),

            "energy_cpu_pkg_gross_j": float("nan"),

            "power_avg_w": float("nan"),

            "energy_channel": str(self.energy_reader.pkg_channel),

            "energy_origin": str(self.energy_reader.origin),

            "weights": str(self.yolo_weights or ""),

            "image_size": int(getattr(self, "yolo_imgsz", self.a.detector["imgsz"])),

            "conf_thres": float(self.a.detector["conf_threshold"]),

            "iou_thres": float(self.a.detector["iou_threshold"]),

            "classes": (",".join(map(str, self.a.detector.get("classes"))) if self.a.detector.get("classes") is not None else "all"),

            "preprocess_s": float("nan"),

            "valid": False,

            "status": "DISABLED",

            "flags": "",

            "error": self.yolo_error or "",

        }



        if not self.yolo_enabled:

            self.sink_yolo.append([row])

            self.yolo_rows.append(row)

            return row



        try:

            torch = self.yolo_torch

            np = self.yolo_np

            tensors = []



            t_pre = time.perf_counter()

            for path in paths:

                with self.yolo_image.open(path) as im:

                    image = np.asarray(im.convert("RGB"))



                boxed, _, _ = self.yolo_letterbox(

                    image, new_shape=(self.yolo_imgsz, self.yolo_imgsz), auto=False

                )

                tensor = (

                    torch.from_numpy(np.ascontiguousarray(boxed))

                    .permute(2, 0, 1)

                    .contiguous()

                    .float()

                    .unsqueeze(0) / 255.0

                )

                tensors.append(tensor)



            row["preprocess_s"] = time.perf_counter() - t_pre



            # La fenetre energetique commence apres le preprocessing.

            before = self.energy_reader.snapshot()

            t0 = time.perf_counter()



            detections_total = 0

            with torch.inference_mode():

                for tensor in tensors:

                    prediction = self.yolo_model(tensor)

                    if isinstance(prediction, (tuple, list)):

                        prediction = prediction[0]



                    detections = self.yolo_nms(

                        prediction, self.yolo_conf, self.yolo_iou, classes=self.yolo_classes

                    )[0]



                    if detections is not None:

                        detections_total += int(detections.shape[0])



            wall_s = time.perf_counter() - t0

            after = self.energy_reader.snapshot()



            delta = self.M["E"].delta(

                before, after, self.energy_reader.pkg_channel

            )



            row.update({

                "detections": detections_total,

                "duration_s": wall_s,

                "dt_perf_s": delta.dt_perf_s,

                "dt_emi_s": delta.dt_emi_s,

                "energy_cpu_pkg_gross_j": delta.e_pkg_j,

                "power_avg_w": delta.p_avg_w,

                "valid": bool(delta.ok),

                "status": "OK" if delta.ok else "INVALID",

                "flags": ";".join(delta.flags),

                "error": "" if delta.ok else "Compteur EMI invalide",

            })



        except Exception as exc:

            row.update({

                "valid": False,

                "status": "ERROR",

                "error": repr(exc),

            })



        self.sink_yolo.append([row])

        self.yolo_rows.append(row)



        energy = row["energy_cpu_pkg_gross_j"]

        if row["valid"]:

            log(

                f"YOLO {mode} r{rep + 1}: "

                f"{row['n_images']} images | "

                f"{row['duration_s']:.2f} s | "

                f"{energy:.4f} J CPU Package"

            )

        else:

            log(f"[YOLO {mode}] {row['status']} : {row['error']}")



        return row



    def measure_yolo(self, rep, rec_dir):

        """Mesure les originaux et reconstructions ; toute erreur invalide la repetition."""

        a = self.a

        tbp = self.M["tbp"]



        original_paths = [

            tbp._frame_path(a.inp_path, a.prefix, a.start_index + i)

            for i in range(a.no_frames)

        ]

        reconstructed_paths = [

            tbp._frame_path(str(rec_dir), a.prefix, a.start_index + i)

            for i in range(a.no_frames)

        ]



        rows = [

            self._measure_yolo_mode(rep, "original", original_paths),

            self._measure_yolo_mode(rep, "reconstructed", reconstructed_paths),

        ]



        errors = []

        expected_modes = ("original", "reconstructed")

        for row, expected_mode in zip(rows, expected_modes):

            energy = row.get("energy_cpu_pkg_gross_j")

            duration = row.get("duration_s")

            if row.get("mode") != expected_mode:

                errors.append(f"mode attendu {expected_mode}, obtenu {row.get('mode')}")

            if row.get("status") != "OK" or row.get("valid") is not True:

                errors.append(

                    f"{expected_mode}: status={row.get('status')}, "

                    f"error={row.get('error')}"

                )

            if not isnum(energy) or float(energy) <= 0:

                errors.append(f"{expected_mode}: energie CPU Package invalide ({energy})")

            if not isnum(duration) or float(duration) <= 0:

                errors.append(f"{expected_mode}: duree invalide ({duration})")

            if row.get("n_images") != a.no_frames:

                errors.append(

                    f"{expected_mode}: {row.get('n_images')} images "

                    f"au lieu de {a.no_frames}"

                )



        if errors:

            raise RuntimeError("Mesure YOLO invalide : " + " ; ".join(errors))



    def type_check_summary(self):

        tot = sum(self.type_check.values())

        bad = {f"{d}:{e}->{o}": n for (d, e, o), n in self.type_check.items() if o in ("I", "P") and o != e}

        unk = sum(n for (d, e, o), n in self.type_check.items() if o == "?")

        return {"n_frames_checked": tot, "n_mismatch": sum(bad.values()), "mismatches": bad, "n_type_unknown": unk,

                "counts": {f"{d}:{e}->{o}": n for (d, e, o), n in sorted(self.type_check.items())},

                "method": "type observÃ© = I si les Ã©tapes exÃ©cutÃ©es sont identiques Ã  celles de l'image 0 (intra par construction), sinon P",

                "all_consistent": tot > 0 and not bad}



    def init_codecs(self):

        from PIL import Image

        from torchvision.transforms import ToTensor

        M, a, tbp = self.M, self.a, self.M["tbp"]

        ckpt = Path(a.checkpoint_file)

        n, gop = a.no_frames, a.gop

        log(f"construction + chargement du checkpoint {ckpt.name} (hors mesure)")

        self.enc = M["BaseLayerCodec"]("enc", root=a.root, closed_gop=a.closed_gop)

        self.ck_info = self.enc.load_checkpoint(str(ckpt))

        self.dec = M["BaseLayerCodec"]("dec", root=a.root, closed_gop=a.closed_gop)

        self.dec.load_checkpoint(str(ckpt))

        self.W, self.H = Image.open(tbp._frame_path(a.inp_path, a.prefix, a.start_index)).size

        if (self.W, self.H) != (a.width, a.height):

            raise RuntimeError(f"rÃ©solution rÃ©elle des images d'entrÃ©e {self.W}x{self.H} != rÃ©solution demandÃ©e "

                               f"{a.width}x{a.height}")

        if a.warmup_frames > 0:

            nw = min(a.warmup_frames, n)

            log(f"warm-up encodage/dÃ©codage sur {nw} image(s) (hors mesure, Ã©cartÃ©)")

            pw = M["Profiler"]()

            recs = []

            with pw.phase("warmup"):

                for i in range(nw):

                    x = ToTensor()(Image.open(tbp._frame_path(a.inp_path, a.prefix, a.start_index + i)).convert("RGB")).unsqueeze(0)

                    with pw.frame(i, "I" if i % gop == 0 else "P", "enc"):

                        r = self.enc.encode_frame(x, i, gop, pw)

                    recs.append((r["payload"], r["ranges"], {kk: tuple(v[1:]) for kk, v in r["shapes"].items()}))

                shapes = {}

                for _, _, sh in recs:

                    shapes.update(sh)

                for i, (pl, rg, _) in enumerate(recs):

                    with pw.frame(i, "I" if i % gop == 0 else "P", "dec"):

                        self.dec.decode_frame(pl, rg, i, gop, shapes, (self.H, self.W), pw)

        self.enc.reset_sequence()

        self.dec.reset_sequence()



    # ---------- enregistrement d'une mesure d'image

    def record(self, rep, direction, i, ftype, prof, extra):

        """Enregistre une image avec la partition Ã©nergÃ©tique V6.1.

           L'Ã©nergie mesurÃ©e est l'Ã©nergie CPU Package brute.

           Aucune soustraction de baseline au repos.

            Aucune Ã©nergie RAM modÃ©lisÃ©e.

            Aucune estimation d'Ã©nergie par simple proportion du temps.

        """

        a = self.a

        M = self.M



        # 1. RÃ©cupÃ©ration de la mesure Ã©nergÃ©tique V6.1

        if not prof.energy_frames:

            raise RuntimeError(

                f"Aucune FrameEnergy V6.1 pour {direction}, image {i}"

            )



        fe = prof.energy_frames[-1]



        if fe.idx != i or fe.direction != direction:

            raise RuntimeError(

                f"FrameEnergy incohÃ©rente : "

                f"attendu ({direction}, {i}), "

                f"obtenu ({fe.direction}, {fe.idx})"

            )



        # 2. VÃ©rification de la structure I/P rÃ©ellement exÃ©cutÃ©e

        obs = observed_frame_type(prof, direction, i)

        self.type_check[(direction, ftype, obs)] += 1



        if obs in ("I", "P") and obs != ftype:

            raise FrameTypeMismatch(

                f"Structure I/P incohÃ©rente avec GOP={a.gop} : "

                f"{direction} image {i} attendue {ftype}, observÃ©e {obs}"

            )



        # 3. DurÃ©e mesurÃ©e par le Profiler classique hÃ©ritÃ©

        pw = next(

            f for f in prof.frames

            if f["dir"] == direction

            and f["frame"] == i

            and f["phase"] == "measured"

        )

        profiler_wall = pw["wall_s"]



        # 4. MÃ©tadonnÃ©es communes aux lignes de partition

        extra = dict(extra)

        codec_time = extra.pop("time_codec_call_s", NAN)

        payload_bytes = extra.pop("payload_bytes", None)

        record_bytes = extra.pop("record_bytes", None)



        metadata = {

            "config_id": a.config_id,

            "checkpoint": a.checkpoint_name,

            "gop": self.a.gop,

            "resolution": f"{self.W}x{self.H}",

            "repeat": rep,

            "repeat_valid": "pending",

            "frame": i,

            "type": ftype,

            "direction": direction,

            "frame_file_index": a.start_index + i,

            "type_observed": obs,

            "time_task_s": profiler_wall,

            "time_profiler_s": profiler_wall,

            "time_codec_call_s": codec_time,

            "time_encode_s": codec_time if direction == "enc" else NAN,

            "time_decode_s": codec_time if direction == "dec" else NAN,

            "payload_bytes": payload_bytes,

            "record_bytes": record_bytes,

        }



        # 5. DÃ©bit et taille du flux

        bm = bitrate_metrics(

            payload_bytes,

            record_bytes,

            self.W * self.H,

            a.fps,

            a.fps_assumed

        )

        metadata.update(bm)

        metadata.update(extra)



        # 6. Appel du profiler Ã©nergÃ©tique V6.1

        if direction == "enc":

            rows = M["encoder_rows"](

                fe,

                baseline=None,

                resolution=None,

                ram=None,

                extra=metadata

            )

        elif direction == "dec":

            rows = M["decoder_rows"](

                fe,

                baseline=None,

                resolution=None,

                ram=None,

                extra=metadata

            )

        else:

            raise ValueError(f"Direction inconnue : {direction}")



        # 7. RÃ©cupÃ©ration de la ligne reprÃ©sentant l'image entiÃ¨re

        frame_rows = [

            r for r in rows

            if r.get("row_kind") == "frame_total"

        ]



        if len(frame_rows) != 1:

            raise RuntimeError(

                f"Nombre incorrect de lignes frame_total : "

                f"{len(frame_rows)} pour {direction}, image {i}"

            )



        row = frame_rows[0]



        # Alias conservÃ©s pour les anciennes validations/statistiques

        row["frame"] = i

        row["type"] = ftype

        row["time_task_s"] = profiler_wall

        row["time_profiler_s"] = profiler_wall

        row["time_codec_call_s"] = codec_time

        row["time_encode_s"] = codec_time if direction == "enc" else NAN

        row["time_decode_s"] = codec_time if direction == "dec" else NAN

        row["payload_bytes"] = payload_bytes

        row["record_bytes"] = record_bytes

        row["profiler_coverage"] = NAN

        row["decomposition_reliable"] = row.get("partition_exact", False)



        # 8. ContrÃ´le de partition Ã©nergÃ©tique

        check = fe.check()



        if not check.get("exact", False):

            self.warn(

                f"{direction} image {i}, rÃ©pÃ©tition {rep} : "

                f"partition Ã©nergÃ©tique V6.1 non exacte "

                f"(erreur pWh={check.get('error_pwh')}, "

                f"erreur hns={check.get('error_hns')})"

            )



        # 9. Conservation de toutes les lignes V6.1

        self.frames_rows.append(row)

        self.comp_rows.extend(rows)



        self.sink_frames.append([row])

        self.sink_comp.append(rows)



        energy = row.get("energy_cpu_pkg_gross_j")



        log(

            f"  r{rep + 1} {direction} {i + 1}/{a.no_frames} "

            f"[{ftype}] "

            f"{profiler_wall:.2f} s | "

            f"CPU Package brut : "

            f"{energy:.4f} J"

            if isnum(energy)

            else

            f"  r{rep + 1} {direction} {i + 1}/{a.no_frames} "

            f"[{ftype}] {profiler_wall:.2f} s | Ã©nergie indisponible"

        )



        return row

    # ---------- une repetition complete et independante

    

    def run_repetition(self, rep):

        """ExÃ©cute une rÃ©pÃ©tition avec le profilage Ã©nergÃ©tique V6.1."""



        from PIL import Image

        from torchvision.transforms import ToTensor



        M, a, tbp = self.M, self.a, self.M["tbp"]

        n, gop = a.no_frames, a.gop



        V6Profiler = M["V6Profiler"]



        info = {"repeat": rep, "outside": {}}



        self.enc.reset_sequence()

        self.dec.reset_sequence()



        # Les deux profilers partagent le mÃªme lecteur Ã©nergÃ©tique.

        p_enc = V6Profiler(self.energy_reader)

        p_dec = V6Profiler(self.energy_reader)



        bs_path = str(

            self.out / "bitstreams" /

            f"{self.a.checkpoint_name}_rep{rep:02d}.vcmb"

        )



        rec_dir = self.out / "reconstructed" / f"rep{rep:02d}"

        rec_dir.mkdir(parents=True, exist_ok=False)



        info["bitstream_path"] = bs_path

        info["rec_dir"] = str(rec_dir)



        self.partial[rep] = info



        hdr = M["SequenceHeader"](

            self.W, self.H, n, gop,

            ckpt_id=self.k,

            closed_gop=a.closed_gop

        )



        writer = M["BitstreamWriter"](bs_path, hdr)



        t_rep = time.perf_counter()



        # =====================================================

        # ENCODAGE

        # =====================================================



        log(

            f"RÃ©p. {rep + 1}/{a.repeats} â€” "

            f"ENCODAGE de {n} images (V6.1)"

        )



        for i in range(n):



            ftype = "I" if i % gop == 0 else "P"



            path = tbp._frame_path(

                a.inp_path,

                a.prefix,

                a.start_index + i

            )



            with p_enc.frame(i, ftype, "enc"):



                # Lecture de l'image

                with p_enc.stage("image_read"):

                    img = Image.open(path).convert("RGB")



                # PrÃ©traitement

                with p_enc.stage("preprocess_to_tensor"):

                    x = ToTensor()(img).unsqueeze(0)



                # Encodage du codec

                t_c0 = time.perf_counter()



                r = self.enc.encode_frame(

                    x, i, gop, p_enc

                )



                t_codec = time.perf_counter() - t_c0



                # Construction de l'enregistrement du bitstream

                # add_frame prÃ©pare l'enregistrement en mÃ©moire.

                with p_enc.stage("bitstream_write"):

                    rec_bytes = writer.add_frame(

                        r["payload"],

                        r["ranges"]

                    )



            hdr.shapes.update({

                kk: tuple(v[1:])

                for kk, v in r["shapes"].items()

            })



            self.record(

                rep,

                "enc",

                i,

                ftype,

                p_enc,

                {

                    "payload_bytes": len(r["payload"]),

                    "record_bytes": rec_bytes,

                    "time_codec_call_s": t_codec

                }

            )



        # Ã‰criture rÃ©elle du fichier hors mesure des frames

        t0 = time.perf_counter()

        sizes = writer.close()



        info["outside"]["bitstream_file_write_close_s"] = (

            time.perf_counter() - t0

        )



        info["sizes"] = sizes



        # =====================================================

        # DÃ‰CODAGE

        # =====================================================



        log(

            f"RÃ©p. {rep + 1}/{a.repeats} â€” "

            f"DÃ‰CODAGE de {n} images depuis {Path(bs_path).name}"

        )



        t0 = time.perf_counter()



        rd = M["BitstreamReader"](bs_path)



        info["outside"]["bitstream_open_s"] = (

            time.perf_counter() - t0

        )



        h = rd.header



        self.dec.reset_sequence()

        self.dec.closed_gop = h.closed_gop



        decoded = 0



        try:



            for i in range(h.n_frames):



                ftype = "I" if i % h.gop == 0 else "P"



                with p_dec.frame(i, ftype, "dec"):



                    # Lecture du bitstream

                    with p_dec.stage("bitstream_read"):

                        payload, ranges, _ = rd.next_frame()



                    # DÃ©codage du codec

                    t_c0 = time.perf_counter()



                    rec = self.dec.decode_frame(

                        payload,

                        ranges,

                        i,

                        h.gop,

                        h.shapes,

                        (h.height, h.width),

                        p_dec

                    )



                    t_codec = time.perf_counter() - t_c0



                    # Ã‰criture de l'image reconstruite

                    with p_dec.stage("image_write"):

                        tbp._save_png(

                            rec,

                            tbp._frame_path(

                                str(rec_dir),

                                a.prefix,

                                a.start_index + i

                            )

                        )



                decoded += 1



                self.record(

                    rep,

                    "dec",

                    i,

                    ftype,

                    p_dec,

                    {

                        "payload_bytes": len(payload),

                        "record_bytes": NAN,

                        "time_codec_call_s": t_codec

                    }

                )



        finally:



            t0 = time.perf_counter()

            rd.close()



            info["outside"]["bitstream_close_read_s"] = (

                time.perf_counter() - t0

            )



        # =====================================================

        # EXPORT DES PROFILS

        # =====================================================



        info["decoded"] = decoded

        info["rep_wall_s"] = time.perf_counter() - t_rep



        p_enc.export(

            str(

                self.out / "metrics" /

                f"{self.a.checkpoint_name}_rep{rep:02d}_enc_profile"

            ),

            meta={

                **self.M["tbp"]._env_meta(a),

                **sizes,

                "repeat": rep

            }

        )



        p_dec.export(

            str(

                self.out / "metrics" /

                f"{self.a.checkpoint_name}_rep{rep:02d}_dec_profile"

            ),

            meta={

                **self.M["tbp"]._env_meta(a),

                "repeat": rep

            }

        )



        info["bitstream_path"] = bs_path

        info["rec_dir"] = str(rec_dir)



        # YOLO apres le profilage VCM : fenetres EMI independantes.

        self.measure_yolo(rep, rec_dir)



        return info



    # ---------- validation automatique d'une repetition

    def validate(self, rep, info, error=None):

        from PIL import Image

        import numpy as np

        a, M, tbp = self.a, self.M, self.M["tbp"]

        n = a.no_frames

        errs, checks = [], {}

        if error:

            errs.append(f"exception pendant la rÃ©pÃ©tition : {error}")

        rows = [r for r in self.frames_rows if r["repeat"] == rep]

        enc = {r["frame"]: r for r in rows if r["direction"] == "enc"}

        dec = {r["frame"]: r for r in rows if r["direction"] == "dec"}

        checks["n_encoded"], checks["n_decoded"] = len(enc), len(dec)

        if len(enc) != n:

            errs.append(f"images encodÃ©es : {len(enc)} != {n}")

        if len(dec) != n:

            errs.append(f"images dÃ©codÃ©es : {len(dec)} != {n}")

        if set(enc) != set(dec):

            errs.append(f"indices encodÃ©s != indices dÃ©codÃ©s (manquants au dÃ©codage : {sorted(set(enc) - set(dec))})")

        bs = info.get("bitstream_path") if info else None

        checks["bitstream_exists"] = bool(bs and os.path.isfile(bs) and os.path.getsize(bs) > 0)

        if not checks["bitstream_exists"]:

            errs.append("bitstream absent ou vide")

        else:

            try:

                rd = M["BitstreamReader"](bs)

                h = rd.header

                if (h.n_frames, h.gop, h.width, h.height) != (n, a.gop, self.W, self.H):

                    errs.append(f"en-tÃªte du flux incohÃ©rent : {(h.n_frames, h.gop, h.width, h.height)} != "

                                f"{(n, a.gop, self.W, self.H)}")

                cnt = 0

                try:

                    while True:

                        pl, _, _ = rd.next_frame()

                        if cnt in enc and len(pl) != enc[cnt]["payload_bytes"]:

                            errs.append(f"image {cnt} : taille de payload du flux != taille Ã  l'encodage")

                        cnt += 1

                        if cnt > n:

                            break

                except EOFError:

                    pass

                rd.close()

                checks["frames_in_bitstream"] = cnt

                if cnt != n:

                    errs.append(f"enregistrements dans le flux : {cnt} != {n}")

            except Exception as e:

                errs.append(f"flux illisible : {e!r}")

        # correspondance encodage / decodage

        for i in sorted(set(enc) & set(dec)):

            if enc[i]["type"] != dec[i]["type"]:

                errs.append(f"image {i} : type I/P encodÃ© != dÃ©codÃ©")

            if enc[i]["payload_bytes"] != dec[i]["payload_bytes"]:

                errs.append(f"image {i} : payload encodÃ© ({enc[i]['payload_bytes']}) != dÃ©codÃ© ({dec[i]['payload_bytes']})")

        # reconstructions

        rec_dir = Path(info["rec_dir"]) if info else None

        psnrs, rec_hash = [], hashlib.sha256()

        missing, invalid, wrong_size = [], [], []

        for i in range(n):

            p = tbp._frame_path(str(rec_dir), a.prefix, a.start_index + i) if rec_dir else None

            if not p or not os.path.isfile(p):

                missing.append(i)

                continue

            try:

                with Image.open(p) as im:

                    im.load()

                    if im.size != (self.W, self.H):

                        wrong_size.append((i, im.size))

                    rec = np.asarray(im.convert("RGB"), dtype=np.float64)

                rec_hash.update(Path(p).read_bytes())

                with Image.open(tbp._frame_path(a.inp_path, a.prefix, a.start_index + i)) as io:

                    orig = np.asarray(io.convert("RGB"), dtype=np.float64)

                if orig.shape == rec.shape:

                    mse = float(np.mean((orig - rec) ** 2))

                    psnrs.append(10 * math.log10(255.0 ** 2 / mse) if mse > 0 else float("inf"))

            except Exception as e:

                invalid.append((i, repr(e)))

        checks.update({"reconstructions_missing": missing, "reconstructions_invalid": invalid,

                       "reconstructions_wrong_size": wrong_size})

        if missing:

            errs.append(f"reconstructions manquantes : images {missing}")

        if invalid:

            errs.append(f"reconstructions illisibles : {invalid}")

        if wrong_size:

            errs.append(f"dimensions des reconstructions != {(self.W, self.H)} : {wrong_size}")

        if rec_dir and rec_dir.is_dir():

            extra = sorted(set(os.listdir(rec_dir)) - {Path(tbp._frame_path("", a.prefix, a.start_index + i)).name

                                                       for i in range(n)})

            if extra:

                checks["reconstructions_unexpected_files"] = extra

        fin = [p for p in psnrs if math.isfinite(p)]

        checks["psnr_dec_png8_db_mean"] = sum(fin) / len(fin) if fin else NAN

        checks["psnr_dec_png8_db_min"] = min(fin) if fin else NAN

        #if fin and min(fin) < a.min_psnr_db:

            #errs.append(f"PSNR minimal {min(fin):.2f} dB < {a.min_psnr_db} dB : reconstruction aberrante probable")

        checks["bitstream_sha256"] = sha256_file(bs) if checks["bitstream_exists"] else None

        checks["reconstruction_sha256"] = rec_hash.hexdigest()

        # Validation de la partition Ã©nergÃ©tique V6.1

        frame_totals = [r for r in rows if r.get("row_kind") == "frame_total"]

        partition_errors = [

            r for r in frame_totals

            if r.get("partition_exact") is not True

        ]



        checks["energy_partition"] = {

            "expected_frame_totals": 2 * n,

            "observed_frame_totals": len(frame_totals),

            "n_partition_exact": sum(

            1 for r in frame_totals if r.get("partition_exact") is True

            ),

            "n_partition_errors": len(partition_errors),

            "max_abs_error_pwh": max(

                (abs(r.get("partition_error_pwh", 0) or 0)

                for r in frame_totals),

                default=0

            ),

            "max_abs_error_hns": max(

                (abs(r.get("partition_error_hns", 0) or 0)

                for r in frame_totals),

                default=0

            )

        }



        if len(frame_totals) != 2 * n:

            errs.append(

                f"lignes frame_total V6.1 : {len(frame_totals)} != {2*n}"

            )



        if partition_errors:

            errs.append(

                f"{len(partition_errors)} partition(s) Ã©nergÃ©tique(s) V6.1 non exacte(s)"

            )

        # Deux fenetres YOLO obligatoires par repetition.

        yolo_rep = [r for r in self.yolo_rows if r.get("repeat") == rep]

        yolo_by_mode = {r.get("mode"): r for r in yolo_rep}

        yolo_ok = (

            len(yolo_rep) == 2

            and set(yolo_by_mode) == {"original", "reconstructed"}

        )

        for mode in ("original", "reconstructed"):

            row = yolo_by_mode.get(mode)

            if row is None:

                yolo_ok = False

                errs.append(f"mesure YOLO absente : {mode}")

                continue

            if row.get("status") != "OK" or row.get("valid") is not True:

                yolo_ok = False

                errs.append(

                    f"mesure YOLO invalide ({mode}) : "

                    f"{row.get('status')} / {row.get('error')}"

                )

            if row.get("n_images") != n:

                yolo_ok = False

                errs.append(

                    f"mesure YOLO {mode} : {row.get('n_images')} images != {n}"

                )

            if (

                not isnum(row.get("energy_cpu_pkg_gross_j"))

                or float(row["energy_cpu_pkg_gross_j"]) <= 0

            ):

                yolo_ok = False

                errs.append(f"energie YOLO CPU Package invalide ({mode})")

            if not isnum(row.get("duration_s")) or float(row["duration_s"]) <= 0:

                yolo_ok = False

                errs.append(f"duree YOLO invalide ({mode})")



        checks["yolo"] = {

            "valid": bool(yolo_ok),

            "n_rows": len(yolo_rep),

            "modes": sorted(str(r.get("mode")) for r in yolo_rep),

        }



        ok = not errs

        v = {"repeat": rep, "valid": ok, "errors": errs, "checks": checks}

        self.validation[rep] = v

        if not ok:

            for e in errs:

                self.errors.append(f"rÃ©p. {rep} : {e}")

                log(f"[ERREUR VALIDATION] rÃ©p. {rep} : {e}")

        else:

            log(f"validation rÃ©p. {rep + 1} : OK (PSNR PNG8 moyen {fmt(checks['psnr_dec_png8_db_mean'], 2)} dB)")

        # independance : comparaison avec la repetition valide de reference

        ref = next((self.validation[r] for r in sorted(self.validation) if r != rep and self.validation[r]["valid"]), None)

        if ok and ref:

            if ref["checks"]["bitstream_sha256"] != checks["bitstream_sha256"]:

                self.warn(f"rÃ©p. {rep} : bitstream diffÃ©rent de celui de la rÃ©p. {ref['repeat']} (codec non dÃ©terministe "

                          f"d'une passe Ã  l'autre ?) â€” Ã  examiner")

            if ref["checks"]["reconstruction_sha256"] != checks["reconstruction_sha256"]:

                self.warn(f"rÃ©p. {rep} : reconstructions diffÃ©rentes de celles de la rÃ©p. {ref['repeat']}")

        return ok



    def finalize_repetition(self, rep, ok):

        for r in self.frames_rows:

            if r["repeat"] == rep:

                r["repeat_valid"] = bool(ok)

        for r in self.comp_rows:

            if r["repeat"] == rep:

                r["repeat_valid"] = bool(ok)

        if not (self.sink_frames.rewrite(self.frames_rows) and self.sink_comp.rewrite(self.comp_rows)):

            self.warn("rÃ©Ã©criture des CSV impossible (fichier ouvert ailleurs ?) : repeat_valid reste 'pending' dans les CSV ; "

                      "voir repeat_summary.csv / validation.json")





# --------------------------------------------------------------------------------------

# STATISTIQUES V6.1 (uniquement sur les repetitions VALIDES)

# Energie CPU Package brute ; aucune baseline, RAM modelisee ou energie nette.

# --------------------------------------------------------------------------------------



def _safe_sum(values):

    vals = [x for x in values if isnum(x)]

    return sum(vals) if vals else NAN





def _frame_value(r):

    return r.get("frame", r.get("frame_idx", -1))





def _type_value(r):

    return r.get("type", r.get("frame_type", "UNKNOWN"))





def frame_stats(frames_rows):

    g = defaultdict(list)



    for r in frames_rows:

        g[(r["direction"], _frame_value(r), _type_value(r))].append(r)



    out = []

    for (d, i, t), rs in sorted(g.items()):

        row = {

            "direction": d,

            "frame": i,

            "type": t,

            "n_repeats": len(rs),

        }



        for key in FRAME_KEYS:

            row.update(flat(key, agg([r.get(key) for r in rs])))



        row["partition_exact_all_repeats"] = all(

            r.get("partition_exact") is True for r in rs

        )

        row["n_partition_exact"] = sum(

            1 for r in rs if r.get("partition_exact") is True

        )

        row["n_energy_reportable"] = sum(

            1 for r in rs if r.get("energy_reportable") is True

        )

        row["energy_resolution_status"] = ";".join(sorted({

            str(r.get("energy_resolution_status"))

            for r in rs

            if r.get("energy_resolution_status")

        }))



        out.append(row)



    return out





def type_stats(frames_rows):

    """Statistiques par direction et type I/P.

    Les Ã©carts-types entre rÃ©pÃ©titions sont calculÃ©s sur les moyennes

    par rÃ©pÃ©tition, et non sur toutes les images mÃ©langÃ©es.

    """

    out = {}



    for d in ("enc", "dec"):

        for t in ("I", "P"):

            rows = [

                r for r in frames_rows

                if r["direction"] == d and _type_value(r) == t

            ]



            if not rows:

                continue



            reps = sorted({r["repeat"] for r in rows})

            frs = sorted({_frame_value(r) for r in rows})



            s = {

                "n_frames": len(frs),

                "n_repeats": len(reps),

                "n_measurements": len(rows),

                "n_partition_exact": sum(

                    1 for r in rows if r.get("partition_exact") is True

                ),

                "n_energy_reportable": sum(

                    1 for r in rows if r.get("energy_reportable") is True

                ),

            }



            for key in TYPE_KEYS:

                per_rep = [

                    agg([

                        r.get(key) for r in rows

                        if r["repeat"] == rp

                    ])["mean"]

                    for rp in reps

                ]



                per_frame = [

                    agg([

                        r.get(key) for r in rows

                        if _frame_value(r) == fr

                    ])["mean"]

                    for fr in frs

                ]



                ar = agg(per_rep)



                s[key] = {

                    "mean": ar["mean"],

                    "std_between_repeats": ar["std"],

                    "min": ar["min"],

                    "max": ar["max"],

                    "cv_between_repeats": ar["cv"],

                    "std_between_frames": agg(per_frame)["std"],

                }



            out[f"{d}_{t}"] = s



    # Totaux par phase et par rÃ©pÃ©tition

    for d in ("enc", "dec"):

        rows = [r for r in frames_rows if r["direction"] == d]



        if not rows:

            continue



        reps = sorted({r["repeat"] for r in rows})

        s = {"n_repeats": len(reps)}



        for key in (

            "time_task_s",

            "energy_cpu_pkg_gross_j",

        ):

            per_rep = [

                _safe_sum([

                    r.get(key) for r in rows

                    if r["repeat"] == rp

                ])

                for rp in reps

            ]

            s[key + "_sum_over_images_per_pass"] = flat(

                "v", agg(per_rep)

            )



        out[f"{d}_phase_total"] = s



    return out





def component_stats_by_frame(comp_rows):

    """Statistiques des composants instrumentÃ©s.

    Les groupes agrÃ©gÃ©s et les sous-opÃ©rations temporelles sont exclus

    pour Ã©viter tout double comptage.

    """

    allowed = {"stage", "io", "block", "unassigned_gap_total"}

    g = defaultdict(list)



    for r in comp_rows:

        if r.get("row_kind") not in allowed:

            continue



        component = r.get("component", "unknown")

        g[(

            r["direction"],

            _frame_value(r),

            _type_value(r),

            r.get("row_kind"),

            component,

        )].append(r)



    out = []



    for (d, i, t, kind, component), rs in sorted(

        g.items(),

        key=lambda kv: (

            kv[0][0], kv[0][1], kv[0][3], kv[0][4]

        )

    ):

        row = {

            "direction": d,

            "frame": i,

            "type": t,

            "row_kind": kind,

            "component": component,

            "n_repeats": len(rs),

        }



        row.update(flat(

            "time_profiler_s",

            agg([r.get("time_profiler_s") for r in rs])

        ))



        row.update(flat(

            "energy_cpu_pkg_gross_j",

            agg([r.get("energy_cpu_pkg_gross_j") for r in rs])

        ))



        row.update(flat(

            "energy_u_j",

            agg([r.get("energy_u_j") for r in rs])

        ))



        row["n_energy_reportable"] = sum(

            1 for r in rs if r.get("energy_reportable") is True

        )



        row["energy_resolution_status"] = ";".join(sorted({

            str(r.get("energy_resolution_status"))

            for r in rs

            if r.get("energy_resolution_status")

        }))



        out.append(row)



    return out





def component_stats_by_type(comp_rows):

    allowed = {"stage", "io", "block", "unassigned_gap_total"}

    g = defaultdict(list)



    for r in comp_rows:

        if r.get("row_kind") not in allowed:

            continue



        g[(

            r["direction"],

            _type_value(r),

            r.get("row_kind"),

            r.get("component", "unknown"),

        )].append(r)



    out = []



    for (d, t, kind, component), rs in sorted(g.items()):

        reps = sorted({r["repeat"] for r in rs})

        frs = sorted({_frame_value(r) for r in rs})



        row = {

            "direction": d,

            "type": t,

            "row_kind": kind,

            "component": component,

            "n_frames": len(frs),

            "n_repeats": len(reps),

        }



        for key in (

            "time_profiler_s",

            "energy_cpu_pkg_gross_j",

            "energy_u_j",

        ):

            per_rep = [

                agg([

                    r.get(key) for r in rs

                    if r["repeat"] == rp

                ])["mean"]

                for rp in reps

            ]



            per_frame = [

                agg([

                    r.get(key) for r in rs

                    if _frame_value(r) == fr

                ])["mean"]

                for fr in frs

            ]



            row.update(flat(key, agg(per_rep)))

            row[key + "_std_between_frames"] = agg(per_frame)["std"]



        row["n_energy_reportable"] = sum(

            1 for r in rs if r.get("energy_reportable") is True

        )



        out.append(row)



    return out





def bitrate_block(exp, rep_infos, valid_reps, tstats):

    """Bloc bitrate : sÃ©quence et type I/P."""

    a = exp.a



    if a.fps_assumed:

        exp.warn(

            f"--fps non fourni : cadence supposÃ©e {a.fps:g} images/s "

            "pour les dÃ©bits en bit/s."

        )



    rs = [

        r for r in repeat_summary(exp, rep_infos)

        if r["repeat"] in valid_reps

    ]



    seq = {

        k[4:]: agg([r[k] for r in rs])

        for k in (rs[0] if rs else {})

        if k.startswith("seq_")

    }



    by = {

        key: {

            k: s[k]["mean"]

            for k in BITRATE_KEYS

            if k in s

        }

        for key, s in tstats.items()

        if not key.endswith("phase_total")

    }



    return {

        "fps": a.fps,

        "fps_assumed": a.fps_assumed,

        "definition": (

            "bit/s = bits par image x fps (Ã©quivalent) ; "

            "payload = octets codÃ©s ; record = payload + cadrage ; "

            "file = fichier .vcmb complet."

        ),

        "sequence_across_repeats": seq,

        "per_frame_by_direction_type": by,

    }





def repeat_summary(exp, rep_infos):

    """Bilan par rÃ©pÃ©tition V6.1, sans baseline ni Ã©nergie nette."""

    out = []



    for rep in sorted(exp.validation):

        v = exp.validation[rep]



        rows = [

            r for r in exp.frames_rows

            if r["repeat"] == rep

        ]



        info = rep_infos.get(rep, {})



        row = {

            "repeat": rep,

            "valid": v["valid"],

            "n_errors": len(v["errors"]),

            "errors": " | ".join(v["errors"]),

            "bitstream_bytes": (

                (info.get("sizes") or {}).get("total_bytes", NAN)

            ),

        }



        enc_rows = [

            r for r in rows if r["direction"] == "enc"

        ]



        payload_bytes = _safe_sum([

            r.get("payload_bytes") for r in enc_rows

        ])



        record_bytes = _safe_sum([

            r.get("record_bytes") for r in enc_rows

        ])



        sb = sequence_bitrate(

            row["bitstream_bytes"],

            payload_bytes,

            record_bytes,

            len(enc_rows),

            exp.W * exp.H,

            exp.a.fps,

        )



        row.update({f"seq_{k}": val for k, val in sb.items()})

        row["fps_assumed"] = exp.a.fps_assumed



        for d in ("enc", "dec"):

            rd = [r for r in rows if r["direction"] == d]



            row[f"{d}_time_sum_s"] = _safe_sum([

                r.get("time_task_s") for r in rd

            ])



            row[f"{d}_energy_cpu_pkg_gross_sum_j"] = _safe_sum([

                r.get("energy_cpu_pkg_gross_j") for r in rd

            ])



            row[f"{d}_n_partition_exact"] = sum(

                1 for r in rd if r.get("partition_exact") is True

            )



            row[f"{d}_n_energy_reportable"] = sum(

                1 for r in rd if r.get("energy_reportable") is True

            )



            row[f"{d}_n_frames"] = len(rd)



            for tk in TIME_SPLIT_KEYS:

                vv = [

                    r.get(tk) for r in rd

                    if isnum(r.get(tk))

                ]

                row[f"{d}_{tk[:-2]}_sum_s"] = (

                    sum(vv) if vv else NAN

                )



            for t in ("I", "P"):

                rt = [

                    r for r in rd

                    if _type_value(r) == t

                ]



                row[f"{d}_{t}_time_mean_s"] = agg([

                    r.get("time_task_s") for r in rt

                ])["mean"]



                row[f"{d}_{t}_energy_cpu_pkg_gross_mean_j"] = agg([

                    r.get("energy_cpu_pkg_gross_j") for r in rt

                ])["mean"]



        row["n_partition_exact"] = sum(

            1 for r in rows if r.get("partition_exact") is True

        )



        row["n_partition_errors"] = sum(

            1 for r in rows if r.get("partition_exact") is not True

        )



        row["n_energy_reportable"] = sum(

            1 for r in rows if r.get("energy_reportable") is True

        )



        row["n_frames_decomposition_unreliable"] = (

            row["n_partition_errors"]

        )



        statuses = sorted({

            str(r.get("energy_resolution_status"))

            for r in rows

            if r.get("energy_resolution_status")

        })



        row["energy_resolution_statuses"] = ";".join(statuses)



        row["psnr_dec_png8_db_mean"] = (

            v["checks"].get("psnr_dec_png8_db_mean", NAN)

        )



        for k_, lab in (

            ("bitstream_file_write_close_s", "outside_bitstream_file_write_close_s"),

            ("bitstream_open_s", "outside_bitstream_open_s"),

            ("bitstream_close_read_s", "outside_bitstream_close_read_s"),

        ):

            row[lab] = (info.get("outside") or {}).get(k_, NAN)



        row["rep_wall_s"] = info.get("rep_wall_s", NAN)

        row["bitstream_sha256"] = v["checks"].get("bitstream_sha256")

        row["reconstruction_sha256"] = v["checks"].get(

            "reconstruction_sha256"

        )



        out.append(row)



    return out



# --------------------------------------------------------------------------------------

# graphiques

# --------------------------------------------------------------------------------------



# --------------------------------------------------------------------------------------

# FIGURES ET RECAPITULATIF V6.1

# CPU Package brut ; aucune energie nette, RAM modelisee ou energie estimee.

# --------------------------------------------------------------------------------------



def make_figures(exp, fstats, cs_frame, cs_type, tstats, valid_rows, label, unreliable):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from matplotlib.ticker import MaxNLocator



    figdir = exp.out / "figures"

    figdir.mkdir(exist_ok=True)



    COL = {"I": "#8c564b", "P": "#2ca02c"}

    C_DIR = {"enc": "#1f77b4", "dec": "#d62728"}

    DIRN = {"enc": "Encodage", "dec": "DÃ©codage"}

    BASE = "VCM Base Layer"



    made = []

    reps_used = sorted({r["repeat"] for r in valid_rows})



    def err(sd):

        return sd if isnum(sd) else 0.0



    def done(fig, name, title):

        fig.suptitle(title, fontweight="bold")

        fig.tight_layout(rect=(0, 0, 1, 0.95))

        fig.savefig(figdir / f"{name}.png", dpi=300)

        fig.savefig(figdir / f"{name}.pdf")

        plt.close(fig)

        made.append(name)



    def frame_ticks(rs):

        return [

            "I" if r["type"] == "I" else f"P{r['frame']}"

            for r in rs

        ]



    # 1. Energie CPU Package brute par image

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))



    for ax, d in zip(axes, ("enc", "dec")):

        rs = sorted(

            [r for r in fstats if r["direction"] == d],

            key=lambda r: r["frame"]

        )



        x = list(range(len(rs)))



        ax.errorbar(

            x,

            [r["energy_cpu_pkg_gross_j_mean"] for r in rs],

            yerr=[

                err(r["energy_cpu_pkg_gross_j_std"])

                for r in rs

            ],

            fmt="-o",

            color=C_DIR[d],

            capsize=3,

            ms=4,

            lw=1.2

        )



        ax.set_xticks(x)

        ax.set_xticklabels(frame_ticks(rs))

        ax.set_xlabel("Image")

        ax.set_ylabel("Energie CPU Package brute (J)")

        ax.set_ylim(bottom=0)

        ax.grid(alpha=.3)

        ax.set_title(DIRN[d])



    done(fig, "fig1_cpu_pkg_energy_per_frame",

         f"Energie CPU Package par image â€” {BASE}")



    # 2. Temps par image

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))



    for ax, d in zip(axes, ("enc", "dec")):

        rs = sorted(

            [r for r in fstats if r["direction"] == d],

            key=lambda r: r["frame"]

        )



        x = list(range(len(rs)))



        ax.errorbar(

            x,

            [r["time_task_s_mean"] for r in rs],

            yerr=[err(r["time_task_s_std"]) for r in rs],

            fmt="-o",

            color=C_DIR[d],

            capsize=3,

            ms=4,

            lw=1.2

        )



        ax.set_xticks(x)

        ax.set_xticklabels(frame_ticks(rs))

        ax.set_xlabel("Image")

        ax.set_ylabel("Temps (s)")

        ax.set_ylim(bottom=0)

        ax.grid(alpha=.3)

        ax.set_title(DIRN[d])



    done(fig, "fig2_time_per_frame",

         f"Temps par image â€” {BASE}")



    # 3. Comparaison encodeur/decodeur et I/P

    metrics = (

        ("time_task_s", "Temps (s)"),

        ("energy_cpu_pkg_gross_j", "CPU Package brut (J)"),

    )



    def grouped(name, title, xgroups, series, lookup, colors):

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        width = 0.36



        for ax, (metric, ylabel) in zip(axes, metrics):

            for j, (series_key, series_label) in enumerate(series):

                for xi, (xkey, xlabel) in enumerate(xgroups):

                    s = lookup(xkey, series_key)



                    if not s or metric not in s:

                        continue



                    stat = s[metric]



                    ax.bar(

                        xi + (j - .5) * width,

                        stat["mean"],

                        width,

                        yerr=err(stat["std_between_repeats"]),

                        capsize=4,

                        color=colors[series_key],

                        alpha=.85,

                        edgecolor="k",

                        linewidth=.5,

                        label=series_label if xi == 0 else None

                    )



            ax.set_xticks(range(len(xgroups)))

            ax.set_xticklabels([x[1] for x in xgroups])

            ax.set_ylabel(ylabel)

            ax.set_ylim(bottom=0)

            ax.grid(axis="y", alpha=.3)



        axes[0].legend(fontsize=8)

        done(fig, name, title)



    grouped(

        "fig3_encode_vs_decode",

        f"Encodage vs dÃ©codage â€” {BASE}",

        [("I", "Image I"), ("P", "Image P")],

        [("enc", "Encodage"), ("dec", "DÃ©codage")],

        lambda t, d: tstats.get(f"{d}_{t}"),

        C_DIR

    )



    grouped(

        "fig4_I_vs_P",

        f"Image I vs image P â€” {BASE}",

        [("enc", "Encodage"), ("dec", "DÃ©codage")],

        [("I", "Image I"), ("P", "Image P")],

        lambda d, t: tstats.get(f"{d}_{t}"),

        COL

    )



    # 4. Temps par composant

    panels = (

        ("enc", "I"), ("enc", "P"),

        ("dec", "I"), ("dec", "P")

    )



    fig, axes = plt.subplots(2, 2, figsize=(12, 8))



    for ax, (d, t) in zip(axes.ravel(), panels):

        rs = [

            r for r in cs_type

            if r["direction"] == d

            and r["type"] == t

            and isnum(r.get("time_profiler_s_mean"))

            and r["time_profiler_s_mean"] > 0

        ]



        rs.sort(key=lambda r: r["time_profiler_s_mean"])



        labels = [r["component"] for r in rs]

        values = [r["time_profiler_s_mean"] for r in rs]

        errors = [

            err(r.get("time_profiler_s_std"))

            for r in rs

        ]



        ax.barh(

            labels,

            values,

            xerr=errors,

            color=COL[t],

            alpha=.8,

            edgecolor="k",

            linewidth=.4,

            capsize=2

        )



        ax.set_xlabel("Temps mesurÃ© (s)")

        ax.tick_params(axis="y", labelsize=7)

        ax.grid(axis="x", alpha=.3)

        ax.set_title(f"{DIRN[d]} â€” image {t}")



    done(fig, "fig5_component_time",

         f"Temps mesurÃ© par composant â€” {BASE}")



    # 5. Energie CPU Package par fenÃªtre de composant.

    # Attention : rÃ©solution du compteur non caractÃ©risÃ©e si energy_reportable=False.

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))



    for ax, (d, t) in zip(axes.ravel(), panels):

        rs = [

            r for r in cs_type

            if r["direction"] == d

            and r["type"] == t

            and isnum(r.get("energy_cpu_pkg_gross_j_mean"))

        ]



        rs.sort(key=lambda r: r["energy_cpu_pkg_gross_j_mean"])



        labels = [r["component"] for r in rs]

        values = [

            r["energy_cpu_pkg_gross_j_mean"]

            for r in rs

        ]

        errors = [

            err(r.get("energy_cpu_pkg_gross_j_std"))

            for r in rs

        ]



        ax.barh(

            labels,

            values,

            xerr=errors,

            color="#1f77b4",

            alpha=.85,

            edgecolor="k",

            linewidth=.4,

            capsize=2

        )



        ax.set_xlabel("CPU Package brut par fenÃªtre (J)")

        ax.tick_params(axis="y", labelsize=7)

        ax.grid(axis="x", alpha=.3)

        ax.set_title(f"{DIRN[d]} â€” image {t}")



    fig.text(

        .5, .01,

        "Ã‰nergie mesurÃ©e sur les fenÃªtres ; rÃ©solution Ã  caractÃ©riser avant publication.",

        ha="center",

        fontsize=8

    )



    fig.tight_layout(rect=(0, .035, 1, .95))

    fig.savefig(figdir / "fig6_component_cpu_pkg_windows.png", dpi=300)

    fig.savefig(figdir / "fig6_component_cpu_pkg_windows.pdf")

    plt.close(fig)

    made.append("fig6_component_cpu_pkg_windows")



    # 6. VariabilitÃ© entre rÃ©pÃ©titions

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))



    for row_i, (key, ylabel) in enumerate((

        ("time_task_s", "Temps (s)"),

        ("energy_cpu_pkg_gross_j", "CPU Package brut (J)")

    )):

        for col_i, d in enumerate(("enc", "dec")):

            ax = axes[row_i, col_i]



            for t in ("I", "P"):

                ys = []



                for rp in reps_used:

                    vals = [

                        r.get(key)

                        for r in valid_rows

                        if r["direction"] == d

                        and _type_value(r) == t

                        and r["repeat"] == rp

                    ]



                    ys.append(agg(vals)["mean"])



                if any(isnum(y) for y in ys):

                    ax.plot(

                        reps_used,

                        ys,

                        "-o",

                        color=COL[t],

                        ms=4,

                        lw=1.2,

                        label=f"Image {t}"

                    )



            ax.set_xlabel("RÃ©pÃ©tition")

            ax.set_ylabel(ylabel)

            ax.set_ylim(bottom=0)

            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

            ax.grid(alpha=.3)

            ax.set_title(DIRN[d])



    axes[0, 0].legend(fontsize=8)

    done(fig, "fig7_variability_across_repeats",

         f"VariabilitÃ© entre rÃ©pÃ©titions â€” {BASE}")



    # 7. Partition Ã©nergÃ©tique : fractions attribuÃ©e et non attribuÃ©e

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))



    for ax, d in zip(axes, ("enc", "dec")):

        types = []

        assigned = []

        unassigned = []



        for t in ("I", "P"):

            rs = [

                r for r in fstats

                if r["direction"] == d

                and r["type"] == t

            ]



            if not rs:

                continue



            av = agg([

                r.get("assigned_energy_fraction_mean")

                for r in rs

            ])["mean"]



            uv = agg([

                r.get("unassigned_energy_fraction_mean")

                for r in rs

            ])["mean"]



            if isnum(av) and isnum(uv):

                types.append(t)

                assigned.append(100 * av)

                unassigned.append(100 * uv)



        if types:

            ax.bar(

                types,

                assigned,

                label="Ã‰nergie attribuÃ©e",

                color="#1f77b4"

            )

            ax.bar(

                types,

                unassigned,

                bottom=assigned,

                label="Ã‰nergie non attribuÃ©e",

                color="#ff7f0e"

            )



        ax.set_ylim(0, 100)

        ax.set_ylabel("Part de l'Ã©nergie CPU Package (%)")

        ax.set_title(DIRN[d])

        ax.grid(axis="y", alpha=.3)



    axes[0].legend(fontsize=8)

    done(fig, "fig8_energy_partition",

         f"Partition Ã©nergÃ©tique â€” {BASE}")



    return made





# --------------------------------------------------------------------------------------

def print_summary(exp, tstats, cs_type, label):

    a = exp.a



    print("\n" + "=" * 105)

    print(

        f"RÃ‰CAPITULATIF V6.1 â€” config {a.config_id} "

        f"(GOP {a.gop}, {exp.W}x{exp.H}, {a.checkpoint_name})"

    )

    print(f"[{label}]")

    print("=" * 105)



    print("\nÃ‰NERGIE CPU PACKAGE BRUTE ET TEMPS PAR IMAGE")

    print(

        f"| {'Phase/type':<15} | {'Images':>6} | "

        f"{'Temps (s)':>20} | {'CPU Package brut (J)':>25} | "

        f"{'Puissance moyenne (W)':>23} |"

    )

    print("|" + "-" * 100 + "|")



    for key, s in tstats.items():

        if key.endswith("phase_total"):

            continue



        d, t = key.split("_")



        time_stat = s["time_task_s"]

        energy_stat = s["energy_cpu_pkg_gross_j"]

        power_stat = s["power_cpu_pkg_avg_w"]



        phase = ("Encodage " if d == "enc" else "DÃ©codage ") + t



        print(

            f"| {phase:<15} | {s['n_frames']:>6} | "

            f"{pm(time_stat['mean'], time_stat['std_between_repeats']):>20} | "

            f"{pm(energy_stat['mean'], energy_stat['std_between_repeats']):>25} | "

            f"{pm(power_stat['mean'], power_stat['std_between_repeats'], 2):>23} |"

        )



    print("\nSTATUT DE LA MESURE Ã‰NERGÃ‰TIQUE")



    for d in ("enc", "dec"):

        rows = [

            s for k, s in tstats.items()

            if k.startswith(d + "_") and not k.endswith("phase_total")

        ]



        if not rows:

            continue



        n_frames = sum(s["n_measurements"] for s in rows)

        n_reportable = sum(s["n_energy_reportable"] for s in rows)

        n_partition = sum(s["n_partition_exact"] for s in rows)



        print(

            f"  {DIRN[d] if 'DIRN' in globals() else d}: "

            f"{n_partition}/{n_frames} partitions exactes ; "

            f"{n_reportable}/{n_frames} mesures reportables."

        )



    print(

        "\nNote : partition exacte et Ã©nergie reportable sont deux critÃ¨res "

        "diffÃ©rents. La rÃ©solution du compteur doit Ãªtre caractÃ©risÃ©e."

    )



    print("\nTEMPS MESURÃ‰S PAR PHASE (s/image)")



    print(

        f"| {'Phase/type':<15} | {'PrÃ©traitement':>14} | "

        f"{'Codec':>12} | {'Flux':>12} | "

        f"{'Post-traitement':>16} | {'RÃ©sidu':>12} |"

    )

    print("|" + "-" * 94 + "|")



    for key, s in tstats.items():

        if key.endswith("phase_total"):

            continue



        d, t = key.split("_")



        codec = "time_encode_s" if d == "enc" else "time_decode_s"



        def m(k):

            return fmt(s[k]["mean"], 3)



        phase = ("Encodage " if d == "enc" else "DÃ©codage ") + t



        print(

            f"| {phase:<15} | {m('time_preprocess_s'):>14} | "

            f"{m(codec):>12} | {m('time_bitstream_s'):>12} | "

            f"{m('time_postprocess_s'):>16} | "

            f"{m('time_other_residual_s'):>12} |"

        )



    print("\nDÃ‰BIT")



    print(

        f"| {'Phase/type':<15} | {'Bits payload':>13} | "

        f"{'bpp payload':>12} | {'bit/s payload':>14} | "

        f"{'bpp flux':>10} | {'bit/s flux':>12} |"

    )

    print("|" + "-" * 94 + "|")



    for key, s in tstats.items():

        if key.endswith("phase_total"):

            continue



        d, t = key.split("_")

        phase = ("Encodage " if d == "enc" else "DÃ©codage ") + t



        print(

            f"| {phase:<15} | {fmt(s['bits_payload']['mean'], 0):>13} | "

            f"{fmt(s['bpp_payload']['mean'], 4):>12} | "

            f"{fmt(s['bitrate_payload_bps']['mean'], 0):>14} | "

            f"{fmt(s['bpp_frame']['mean'], 4):>10} | "

            f"{fmt(s['bitrate_record_bps']['mean'], 0):>12} |"

        )



    print("\nCOMPOSANTS â€” TEMPS MESURÃ‰S ET Ã‰NERGIE CPU PACKAGE PAR FENÃŠTRE")



    for d in ("enc", "dec"):

        for t in ("I", "P"):

            rows = [

                r for r in cs_type

                if r["direction"] == d

                and r["type"] == t

                and isnum(r.get("time_profiler_s_mean"))

                and r["time_profiler_s_mean"] > 0

            ]



            if not rows:

                continue



            print(

                f"\n  {'Encodage' if d == 'enc' else 'DÃ©codage'} "

                f"â€” image {t}"

            )



            for r in sorted(

                rows,

                key=lambda x: x["time_profiler_s_mean"],

                reverse=True

            ):

                print(

                    f"    {r['component']:<40} "

                    f"{pm(r['time_profiler_s_mean'], r['time_profiler_s_std']):>18} s "

                    f"{fmt(r['energy_cpu_pkg_gross_j_mean']):>12} J "

                    f"par fenÃªtre"

                )



    print(

        "\nAvertissement : l'Ã©nergie par fenÃªtre est une mesure CPU Package "

        "brute. Ne pas l'interprÃ©ter comme une Ã©nergie de composant "

        "validÃ©e tant que la rÃ©solution du compteur n'est pas caractÃ©risÃ©e."

    )



# --------------------------------------------------------------------------------------

def estimate_seconds(a):

    """Estimation indicative de la durÃ©e, sans mesure d'Ã©nergie au repos."""

    n, gop = a.no_frames, a.gop



    n_i = len([i for i in range(n) if i % gop == 0])

    n_p = n - n_i



    per_pass = (

        n_i * (a.est_enc_I_s + a.est_dec_I_s)

        + n_p * (a.est_enc_P_s + a.est_dec_P_s)

    )



    nw = min(a.warmup_frames, n)



    warm = sum(

        (a.est_enc_I_s + a.est_dec_I_s)

        if i % gop == 0

        else (a.est_enc_P_s + a.est_dec_P_s)

        for i in range(nw)

    )



    estimated_total = (

        a.repeats * per_pass * 1.03

        + warm

        + a.cooldown

        + 60

    )



    return estimated_total, per_pass



def check_energy(a):

    """Test V6.1 du compteur CPU Package via Windows EMI, sans baseline ni RAM modÃ©lisÃ©e."""

    import v6_energy_v61 as E



    secs = float(a.check_seconds)

    if secs <= 0:

        print("[ERREUR] check_seconds doit Ãªtre strictement positif.")

        return 2



    checks = {}

    notes = []



    try:

        backend = E.WindowsEmiBackend()

        reader = E.EnergyReader(backend)

        channel = reader.pkg_channel



        print(f"Backend          : {type(backend).__name__}")

        print(f"Origine          : {reader.origin}")

        print(f"Canal Package    : {channel}")

        print(f"Canaux disponibles : {backend.channel_names()}")



        checks["windows_emi_backend"] = isinstance(

            backend, E.WindowsEmiBackend

        )

        checks["package_channel_present"] = channel in backend.channel_names()

        checks["hardware_not_simulated"] = not backend.is_simulated



        before = reader.snapshot()



        # Charge CPU pendant la durÃ©e demandÃ©e.

        t0 = time.perf_counter()

        x = 0.0

        while time.perf_counter() - t0 < secs:

            x = (x + math.sqrt(x + 1.0)) % 1e6

        busy_wall_s = time.perf_counter() - t0



        after = reader.snapshot()

        d = E.delta(before, after, channel)



        checks["counter_delta_valid"] = d.ok

        checks["package_energy_positive"] = d.d_pwh > 0 and d.e_pkg_j > 0

        checks["emi_timestamp_advances"] = d.d_hns > 0

        checks["perf_timestamp_advances"] = d.dt_perf_s > 0



        if not d.ok:

            notes.append(f"Compteur invalide : {d.flags}")



        if d.d_pwh <= 0:

            notes.append("Aucune progression Ã©nergÃ©tique Package dÃ©tectÃ©e.")



        if d.d_hns <= 0:

            notes.append("Horodatage EMI non progressif.")



        result = {

            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),

            "method": "V6.1 Windows EMI - CPU Package gross",

            "channel": channel,

            "origin": reader.origin,

            "seconds_requested": secs,

            "busy_wall_s": busy_wall_s,

            "before_counter": list(before.counters[channel]),

            "after_counter": list(after.counters[channel]),

            "delta": {

                "d_pwh": d.d_pwh,

                "d_hns": d.d_hns,

                "energy_cpu_pkg_gross_j": d.e_pkg_j,

                "duration_emi_s": d.dt_emi_s,

                "duration_perf_s": d.dt_perf_s,

                "average_power_w": d.p_avg_w,

                "flags": list(d.flags),

                "ok": d.ok,

            },

            "checks": checks,

            "notes": notes,

            "backend": backend.describe(),

            "read_latency_count": len(reader.latencies),

            "read_latency_mean_s": (

                sum(reader.latencies) / len(reader.latencies)

                if reader.latencies else NAN

            ),

            "machine": collect_machine_metadata(a),

            "limitations": [

                "Test fonctionnel du compteur uniquement.",

                "Aucune caractÃ©risation de rÃ©solution.",

                "Aucune soustraction d'Ã©nergie au repos.",

                "Aucune Ã©nergie RAM estimÃ©e.",

                "Ã‰nergie mesurÃ©e limitÃ©e au CPU Package.",

            ],

        }



    except Exception as e:

        print(f"[ERREUR V6.1] {type(e).__name__}: {e}")

        notes.append(f"{type(e).__name__}: {e}")

        result = {

            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),

            "method": "V6.1 Windows EMI - CPU Package gross",

            "checks": checks,

            "notes": notes,

            "error": traceback.format_exc(),

        }



    ok = bool(checks) and all(checks.values())



    print("\n" + "=" * 72)

    for name, passed in checks.items():

        print(f"  [{'OK' if passed else 'Ã‰CHEC'}] {name}")



    if "delta" in result:

        d = result["delta"]

        print(f"\nÃ‰nergie CPU Package : {d['energy_cpu_pkg_gross_j']:.9f} J")

        print(f"DurÃ©e EMI           : {d['duration_emi_s']:.6f} s")

        print(f"Puissance moyenne   : {d['average_power_w']:.6f} W")



    for note in notes:

        print(f"[NOTE] {note}")



    print("\nRÃ‰SULTAT :", "TEST COMPTEUR RÃ‰USSI" if ok else "TEST COMPTEUR Ã‰CHOUÃ‰")

    print("=" * 72)



    out = Path(a.results_root)

    out.mkdir(parents=True, exist_ok=True)



    stamp = time.strftime("%Y%m%d_%H%M%S")

    report_path = out / f"_energy_check_v61_{stamp}.json"

    suffix = 1

    while report_path.exists():

        report_path = out / f"_energy_check_v61_{stamp}_{suffix}.json"

        suffix += 1



    dump_json(report_path, result)

    print(f"Rapport : {report_path}")



    return 0 if ok else 2





def run_experiment(a, trace):

    """ExÃ©cute UNE configuration (paramÃ¨tres dÃ©jÃ  rÃ©solus depuis le YAML dans `a`, traÃ§abilitÃ© dans `trace`)."""

    n, gop, R = a.no_frames, a.gop, a.repeats

    if R < 1 or n < 1:

        sys.exit("[ERREUR] --repeats et --no_frames doivent Ãªtre >= 1")

    miss = [f for f in REQUIRED if not (ROOT / f).exists()]

    if miss:

        sys.exit(f"[ERREUR] fichiers manquants dans {ROOT} : {miss}")

    out_dir = Path(a.out_dir)

    n_i = len([i for i in range(n) if i % gop == 0])

    frames_missing = [a.start_index + i for i in range(n)

                      if not os.path.exists(os.path.join(a.inp_path, f"{a.prefix}{a.start_index + i:03d}.png"))]

    ckpt = Path(a.checkpoint_file)

    total, per_pass = estimate_seconds(a)



    print("=" * 80)

    print(f"PLAN â€” exp.3 {VERSION} : Ã©nergie/temps par image (I/P) et par composant")

    print("=" * 80)

    print(f"Images          : {n} (fichiers {a.prefix}{a.start_index:03d}..{a.prefix}{a.start_index + n - 1:03d}) ; "

          f"GOP={gop} -> {n_i} image(s) I + {n - n_i} P")

    print(f"RÃ©pÃ©titions     : {R} passe(s) complÃ¨te(s) indÃ©pendantes -> {R * n} mesures d'encodage + {R * n} de dÃ©codage")

    print(f"Checkpoint      : {ckpt}")

    print(f"RÃ©sultats       : {out_dir}")

    print(f"DurÃ©e estimÃ©e   : {hms(total)} (environ {hms(per_pass)} par passe ; limite {a.max_hours:g} h)")

    errors, notes = [], []

    if frames_missing:

        errors.append(f"images introuvables : {frames_missing[:10]} dans {a.inp_path}")

    if not ckpt.exists():

        errors.append(f"checkpoint introuvable : {ckpt}")

    if out_dir.exists() and any(out_dir.iterdir()):

        errors.append(f"{out_dir} existe dÃ©jÃ  : rien n'est Ã©crasÃ© ; changez l'identifiant ou un paramÃ¨tre dans le YAML")

    if R < MIN_FINAL_REPEATS:

        notes.append(f"{R} rÃ©pÃ©tition(s) < {MIN_FINAL_REPEATS} : exÃ©cution PILOTE, pas un rÃ©sultat final")

    if R < 2:

        notes.append("1 seule rÃ©pÃ©tition : Ã©cart-type entre rÃ©pÃ©titions non dÃ©fini")

    if total > a.max_hours * 3600:

        errors.append(f"durÃ©e estimÃ©e {hms(total)} > {a.max_hours:g} h : rÃ©duisez --repeats/--no_frames ou passez --max_hours")

    if n_i == 1:

        notes.append("une seule image I par passe : sa variabilitÃ© vient uniquement des rÃ©pÃ©titions")

    if not a.fps > 0:

        errors.append(f"--fps={a.fps} doit Ãªtre > 0")

    cc = find_concurrent_codecarbon()

    if cc["processes"]:

        notes.append(f"autres processus Python liÃ©s Ã  CodeCarbon/expÃ©riences : {cc['processes']} â€” fermez-les avant la mesure")

    if cc["lock_files"]:

        notes.append(f"fichiers CodeCarbon dans le dossier temporaire (lecture seule, non supprimÃ©s) : {cc['lock_files']}")

    if not cc["psutil"]:

        notes.append("psutil absent : dÃ©tection des processus concurrents et mÃ©tadonnÃ©es machine limitÃ©es")

    if importlib.util.find_spec("codecarbon") is None:

        errors.append("codecarbon n'est pas installÃ© dans cet environnement")

    # verification d'API (imports lourds : torch, codec ; AUCUN modÃ¨le construit, AUCUN tracker lancÃ©)

    M, api_problems = None, []

    try:

        M = load_modules()

        api_problems = check_api(M)

    except Exception as e:

        errors.append(f"import des modules du projet impossible : {e!r}")

    for p in api_problems:

        errors.append(f"API : {p}")

    if M is not None and not api_problems:

                print("API             : signatures vÃ©rifiÃ©es (BaseLayerCodec, Bitstream*, V6Profiler, EnergyReader, test_base_profiled)")

    for nt in notes:

        print(f"[INFO] {nt}")

    for e in errors:

        print(f"[ERREUR] {e}")

    if a.dry_run:

        print("\n--dry_run : rien n'a Ã©tÃ© lancÃ©." + (" Corrigez les erreurs ci-dessus." if errors else " ContrÃ´les OK."))

        sys.exit(2 if errors else 0)

    if errors:

        sys.exit(2)



    M["torch"].set_num_threads(a.threads)

    out_dir.mkdir(parents=True, exist_ok=False)

    for sub in ("bitstreams", "reconstructed", "metrics", "figures"):

        (out_dir / sub).mkdir()

    log.path = out_dir / "experiment_log.txt"

    dump_json(out_dir / "detector_params.json", {

        "detector": trace["detector"],

        "hash": trace["detector_hash"],

        "runtime": {

            "weights_path": a.detector_weights_path,

            "imgsz": a.detector["imgsz"],

            "conf_threshold": a.detector["conf_threshold"],

            "iou_threshold": a.detector["iou_threshold"],

            "classes": a.detector.get("classes"),

            "device": a.detector["device"],

        },

    })

    dump_json(out_dir / "config_resolved.json", trace["resolved_parameters"])

    try:

        (out_dir / "experiment_config_snapshot.yaml").write_bytes(Path(trace["config_file"]).read_bytes())

    except Exception:

        pass

    exp = Experiment(a, M, out_dir)

    for nt in notes:

        exp.warn(nt)

    log(f"DÃ©but exp.3 {VERSION} : {n} images, {R} rÃ©pÃ©tition(s), GOP={gop}, checkpoint {a.checkpoint_name}, {a.width}x{a.height}, threads={a.threads}")

    log("Fermez les autres applications, secteur branchÃ©, plan d'alimentation fixe, ne touchez pas Ã  la machine.")

    status, rep_infos = "SUCCESS", {}

    meta = {"version": VERSION, "machine": collect_machine_metadata(a), "params": vars(a),

            "concurrent_codecarbon_check": cc, "api_check": "OK",

            "reproducibility": collect_repro_metadata(a, gop), "config_trace": trace}

    handler = None

    cc_msgs, py_warns = [], []

    try:

        exp.init_codecs()  # HORS mesure Ã©nergÃ©tique : initialisation des codecs

        meta["codec_runtime"] = {"gop_used": gop, "closed_gop": a.closed_gop, "resolution_actual": f"{exp.W}x{exp.H}",

                                 "checkpoint_name": a.checkpoint_name, "checkpoint_id_in_stream_header": exp.k,

                                 "checkpoint_file": a.checkpoint_file, "checkpoint_loaded_return": jsonable(exp.ck_info),

                                 "n_frames": n, "repeats": R, "threads": a.threads}

        

        exp.init_yolo()



        backend = exp.energy_reader.backend

        channels = list(backend.channel_names())

        pkg_channel = exp.energy_reader.pkg_channel



        if pkg_channel != a.expected_channel:

            raise RuntimeError(

                f"Canal CPU Package inattendu : {pkg_channel!r} "

                f"(attendu : {a.expected_channel!r})"

            )



        if pkg_channel not in channels:

            raise RuntimeError(

                f"Canal {pkg_channel!r} absent des canaux EMI disponibles : {channels}"

            )



        backend_info = jsonable(backend.describe())



        log("MÃ©thode d'Ã©nergie : V6.1 Windows EMI â€” CPU Package gross")

        log(f"Canal CPU Package : {pkg_channel}")

        log(f"Canaux EMI disponibles : {channels}")

        log("Ã‰nergie RAM modÃ©lisÃ©e : NON")

        log("Soustraction de baseline : NON")

        log("Attribution des composants : partition temporelle V6.1")



        mach = meta["machine"]

        bat = mach.get("battery")

        if bat and not bat.get("power_plugged"):

            exp.warn("Le portable fonctionne sur batterie : branchez le secteur.")



        meta.update({

            "energy_method": "V6.1 Windows EMI",

            "energy_source": {

                "backend": "WindowsEmiBackend",

                "origin": str(exp.energy_reader.origin),

                "channel": pkg_channel,

                "available_channels": channels,

                "backend_info": backend_info,

            },

            "energy_label": "CPU Package gross (J)",

            "energy_baseline_subtraction": False,

            "ram_energy_modelled": False,

            "component_energy_method": "V6.1 temporal window partition",

        })

        dump_json(out_dir / "metadata.json", meta)



        log(f"Pause avant les rÃ©pÃ©titions : {a.cooldown:g} s")

        time.sleep(a.cooldown)



        for rep in range(R):

            info_r, err_msg = None, None



            try:

                info_r = exp.run_repetition(rep)



            except KeyboardInterrupt:

                status = "INTERRUPTED"

                exp.errors.append(f"RÃ©pÃ©tition {rep} interrompue par l'utilisateur")

                log("[INTERRUPTION] Sauvegarde des mesures dÃ©jÃ  obtenues.")



                partial_info = exp.partial.get(rep, {})

                exp.validate(

                    rep,

                    partial_info,

                    error="interruption utilisateur",

                )

                exp.finalize_repetition(rep, False)

                break



            except Exception as e:

                err_msg = f"{type(e).__name__}: {e}"

                log(f"[ERREUR] RÃ©pÃ©tition {rep} : {err_msg}\n{traceback.format_exc()}")



            info_v = info_r or exp.partial.get(rep, {})

            rep_infos[rep] = info_v



            ok = exp.validate(rep, info_v, error=err_msg)

            exp.finalize_repetition(rep, ok)



            dump_json(

                out_dir / "progress.json",

                {

                    "repeats_requested": R,

                    "repeats_done": rep + 1,

                    "valid": [

                        r for r, v in exp.validation.items() if v["valid"]

                    ],

                    "errors": exp.errors,

                    "elapsed_s": time.perf_counter() - exp.t0_run,

                },

            )



            if err_msg and err_msg.startswith("FrameTypeMismatch"):

                status = "FAILED"

                log(

                    "[ARRÃŠT] Structure I/P incohÃ©rente avec le GOP demandÃ© : "

                    "les rÃ©pÃ©titions suivantes seraient invalides."

                )

                break



    except KeyboardInterrupt:

        status = "INTERRUPTED"

        log("[INTERRUPTION] Pendant l'initialisation.")



    except Exception as e:

        status = "FAILED"

        exp.errors.append(f"{type(e).__name__}: {e}")

        log(f"[ERREUR FATALE] {e}\n{traceback.format_exc()}")





    # ------------------------------------------------------------------ analyse

    valid_reps = sorted(r for r, v in exp.validation.items() if v["valid"])

    n_ok = len(valid_reps)

    if status == "SUCCESS" and n_ok != R:

        status = "PARTIAL" if n_ok > 0 else "FAILED"

    valid_rows = [r for r in exp.frames_rows if r["repeat"] in valid_reps]

    valid_comp = [r for r in exp.comp_rows if r["repeat"] in valid_reps]

    

    write_csv(out_dir / "repeat_summary.csv", repeat_summary(exp, rep_infos))

    dump_json(out_dir / "validation.json", exp.validation)



    meta["frame_type_check"] = exp.type_check_summary()

    if not meta["frame_type_check"]["all_consistent"]:

        exp.warn(

            f"Structure I/P : contrÃ´le non concluant ou incohÃ©rent "

            f"{meta['frame_type_check']}"

        )



    # Source Ã©nergÃ©tique V6.1 : pas de tracker ni de seconde sonde finale.

    energy_reader = exp.energy_reader

    backend = energy_reader.backend

    pkg_channel = energy_reader.pkg_channel

    channels = list(backend.channel_names())



    label = "CPU Package gross (J)"

    meta["energy_source_final"] = {

        "backend": "WindowsEmiBackend",

        "origin": str(energy_reader.origin),

        "channel": pkg_channel,

        "available_channels": channels,

        "backend_info": jsonable(backend.describe()),

    }

    meta["energy_label_final"] = label

    meta["rapl_channel_selection_unchanged_during_run"] = (

        pkg_channel == a.expected_channel and pkg_channel in channels

    )



    if pkg_channel != a.expected_channel or pkg_channel not in channels:

        exp.warn(

            f"Canal CPU Package non conforme : {pkg_channel!r}, "

            f"attendu {a.expected_channel!r}"

        )



        # ---- RÃ©sumÃ© expÃ©rimental V6.1 ----

    summary = {

        "experiment": "exp3_frame_components_v61",

        "protocol": "V6.1 Windows EMI - CPU Package gross",

        "status": status,

        "config_id": a.config_id,

        "checkpoint": a.checkpoint_name,

        "gop": gop,

        "resolution": f"{exp.W}x{exp.H}",

        "repeats_requested": R,

        "repeats_completed": len(exp.validation),

        "repeats_valid": n_ok,

        "is_final_protocol": bool(

            n_ok >= MIN_FINAL_REPEATS and status == "SUCCESS"

        ),

        "energy_label": label,

        "energy_source": meta["energy_source_final"],

        "errors": exp.errors,

        "warnings": exp.warnings,

        "frame_type_check": meta["frame_type_check"],

    }



    tstats, cs_frame, cs_type, fstats = {}, [], [], []

    figs = []



    if valid_rows:

        fstats = frame_stats(valid_rows)

        cs_frame = component_stats_by_frame(valid_comp)

        cs_type = component_stats_by_type(valid_comp)

        tstats = type_stats(valid_rows)



        write_csv(out_dir / "frame_stats_across_repeats.csv", fstats)

        write_csv(out_dir / "component_stats_by_frame.csv", cs_frame)

        write_csv(out_dir / "component_stats_by_type.csv", cs_type)



        # ContrÃ´le de la partition temporelle et Ã©nergÃ©tique V6.1.

        partition_exact = [

            r for r in valid_rows if r.get("partition_exact") is True

        ]

        energy_reportable = [

            r for r in valid_rows if r.get("energy_reportable") is True

        ]

        unreliable = [

            r for r in valid_rows

            if not r.get("decomposition_reliable", False)

        ]



        pwh_errors = [

            abs(r["partition_error_pwh"])

            for r in valid_rows

            if isnum(r.get("partition_error_pwh"))

        ]

        hns_errors = [

            abs(r["partition_error_hns"])

            for r in valid_rows

            if isnum(r.get("partition_error_hns"))

        ]



        gross_energy = [

            r["energy_cpu_pkg_gross_j"]

            for r in valid_rows

            if isnum(r.get("energy_cpu_pkg_gross_j"))

        ]



        summary.update({

            "energy_partition": {

                "n_frame_measurements": len(valid_rows),

                "n_partition_exact": len(partition_exact),

                "partition_exact_all": (

                    len(partition_exact) == len(valid_rows)

                ),

                "n_energy_reportable": len(energy_reportable),

                "max_abs_partition_error_pwh": (

                    max(pwh_errors) if pwh_errors else NAN

                ),

                "max_abs_partition_error_hns": (

                    max(hns_errors) if hns_errors else NAN

                ),

                "n_decomposition_unreliable": len(unreliable),

                "decomposition_reliable_all": not unreliable,

            },

            "energy_cpu_package_gross": {

                "unit": "J",

                "mean_per_frame": (

                    sum(gross_energy) / len(gross_energy)

                    if gross_energy else NAN

                ),

                "total_over_valid_frame_measurements": (

                    sum(gross_energy) if gross_energy else NAN

                ),

                "n_measurements": len(gross_energy),

            },

            "bitrate": bitrate_block(

                exp, rep_infos, valid_reps, tstats

            ),

            "stats_by_direction_and_type": tstats,

        })



        try:

            figs = make_figures(

                exp, fstats, cs_frame, cs_type,

                tstats, valid_rows, label, bool(unreliable)

            )

        except Exception as e:

            exp.warn(f"Ã‰chec de la gÃ©nÃ©ration des figures : {e!r}")



        print_summary(exp, tstats, cs_type, label)



    summary["figures"] = figs

    summary["warnings"] = exp.warnings



    summary["definitions"] = {

        "energy_cpu_pkg_gross_j": (

            "Ã‰nergie brute du package CPU mesurÃ©e par le canal "

            "Windows EMI RAPL Package, en joules."

        ),

        "energy_reportable": (

            "Indique si la mesure satisfait les critÃ¨res de "

            "rÃ©solution Ã©nergÃ©tique dÃ©finis par V6.1."

        ),

        "partition_exact": (

            "Indique si la somme des intervalles attribuÃ©s et "

            "non attribuÃ©s correspond exactement au total du cadre "

            "en pWh et en hns."

        ),

        "component_energy": (

            "Ã‰nergie attribuÃ©e aux fenÃªtres temporelles des composants "

            "par partition V6.1 ; ce n'est pas une estimation "

            "proportionnelle au temps."

        ),

        "unassigned_gap_total": (

            "Ã‰nergie des intervalles non attribuÃ©s Ã  un composant."

        ),

        "time_preprocess_s": (

            "Temps mesurÃ© des Ã©tapes de lecture et de prÃ©traitement."

        ),

        "time_encode_s": (

            "Temps mesurÃ© de l'appel d'encodage."

        ),

        "time_decode_s": (

            "Temps mesurÃ© de l'appel de dÃ©codage."

        ),

        "time_bitstream_s": (

            "Temps mesurÃ© des opÃ©rations de lecture/Ã©criture du bitstream "

            "incluses dans la fenÃªtre instrumentÃ©e."

        ),

        "time_postprocess_s": (

            "Temps mesurÃ© de post-traitement et d'Ã©criture de l'image."

        ),

        "time_other_residual_s": (

            "Temps rÃ©siduel calculÃ©, non mesurÃ© comme une Ã©tape indÃ©pendante."

        ),

        "std_between_repeats": (

            "Ã‰cart-type entre les moyennes des rÃ©pÃ©titions."

        ),

        "std_between_frames": (

            "Ã‰cart-type entre les images."

        ),

        "yolo": "Inférence mesurée séparément sur images originales et reconstruites ; énergie CPU Package brute.",

        "yolo_measurement_scope": "Deux fenêtres EMI indépendantes par répétition ; inférence uniquement, prétraitement chronométré séparément hors fenêtre EMI.",

    }



    meta["outside_measured_tasks"] = {

        "outside_tasks_timed_not_energy": [

            "BitstreamWriter.close",

            "Ouverture du BitstreamReader",

            "Fermeture du BitstreamReader",

        ],

        "outside_tasks_not_measured": [

            "Construction du codec et chargement du checkpoint",

            "Warm-up",

            "Validation, PSNR et calcul des hachages",

            "Ã‰criture des CSV et JSON",

            "Reset de sÃ©quence",

        ],

        "energy_scope": (

            "CPU Package gross uniquement ; aucune soustraction "

            "de baseline et aucune Ã©nergie RAM modÃ©lisÃ©e."

        ),

    }



    meta["limitations"] = [

        (

            "Le canal CPU Package mesure le package processeur "

            "(cÅ“urs, uncore et iGPU selon la plateforme), "

            "pas la consommation Ã©lectrique de toute la machine."

        ),

        (

            "La partition exacte ne prouve pas Ã  elle seule que "

            "la rÃ©solution du compteur est suffisante."

        ),

        (

            "La disponibilitÃ© de energy_reportable dÃ©pend de la "

            "caractÃ©risation de la rÃ©solution Ã©nergÃ©tique."

        ),

        (

            "Les intervalles non attribuÃ©s sont conservÃ©s et ne "

            "sont pas redistribuÃ©s artificiellement aux composants."

        ),

        (

            "Les rÃ©sultats dÃ©pendent de la machine, du checkpoint, "

            "des images, du GOP et de la configuration expÃ©rimentale."

        ),

    ]

    dump_json(out_dir / "summary.json", summary)

    dump_json(out_dir / "metadata.json", meta)

    dump_json(out_dir / "progress.json", {"status": status, "repeats_valid": n_ok, "repeats_requested": R})



    print("\n" + "=" * 80)

    print(f"STATUT : {status} â€” {n_ok}/{R} rÃ©pÃ©tition(s) valide(s)")

    print("=" * 80)

    if exp.errors:

        print("ERREURS")

        for e in exp.errors:

            print(" -", e)

    print("AVERTISSEMENTS")

    for w in exp.warnings:

        print(" -", w)

    print(f"\nDossier : {out_dir}")

    for f_ in ("frame_measurements.csv", "component_time_energy.csv", "frame_stats_across_repeats.csv",

               "component_stats_by_frame.csv", "component_stats_by_type.csv", "repeat_summary.csv",

               "summary.json", "metadata.json", "validation.json", "experiment_log.txt"):

        print(f"  {f_}")

    log("TerminÃ© : " + status)

    sys.exit(0 if status == "SUCCESS" else 1)





class FrameTypeMismatch(RuntimeError):

    """Le type d'image (I/P) rÃ©ellement observÃ© dans le codec diffÃ¨re du type attendu d'aprÃ¨s le GOP."""





def stage_signature(prof, direction, i, phase="measured"):

    return frozenset(r["stage"] for r in prof.records if r["dir"] == direction and r["frame"] == i and r["phase"] == phase)





def observed_frame_type(prof, direction, i, phase="measured"):

    """Type d'image OBSERVÃ‰, sans aucune hypothÃ¨se sur les noms d'Ã©tapes du codec : l'image 0 d'une sÃ©quence est

    forcÃ©ment intra (aucune rÃ©fÃ©rence) ; son ensemble d'Ã©tapes exÃ©cutÃ©es sert de rÃ©fÃ©rence. Une image qui exÃ©cute

    exactement les mÃªmes Ã©tapes est observÃ©e 'I', une image qui en diffÃ¨re (Ã©tapes de mouvement/rÃ©siduel) est 'P'.

    '?' si les Ã©tapes sont indisponibles."""

    ref, cur = stage_signature(prof, direction, 0, phase), stage_signature(prof, direction, i, phase)

    if not ref or not cur:

        return "?"

    return "I" if cur == ref else "P"





def jsonable(o):

    return json.loads(json.dumps(o, default=str))





def library_versions():

    out = {}

    for pkg in ("torch", "torchvision", "numpy", "Pillow", "codecarbon", "PyYAML", "ultralytics", "constriction",

                "psutil", "matplotlib"):

        try:

            out[pkg] = imd.version(pkg)

        except Exception:

            out[pkg] = None

    out["python"] = sys.version.split()[0]

    return out





def other_experiment_processes():

    """D?tecte les exp?riences Python concurrentes hors cha?ne de lancement du lot courant."""

    res = []

    try:

        import psutil

    except ImportError:

        return None



    me = os.getpid()

    skip = {me, os.getppid()}



    try:

        skip.add(int(os.environ.get("VCM_BATCH_PARENT", "0")))

    except (ValueError, TypeError):

        pass



    # Ignorer uniquement les anc?tres qui ex?cutent ce m?me script en mode batch.

    try:

        for ancestor in psutil.Process(me).parents():

            try:

                ancestor_cmd = " ".join(ancestor.cmdline()).lower()

                ancestor_name = (ancestor.name() or "").lower()



                if (

                    "python" in ancestor_name

                    and "experiment3_frame_components" in ancestor_cmd

                    and "--batch" in ancestor_cmd

                ):

                    skip.add(ancestor.pid)

            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):

                continue

    except (psutil.NoSuchProcess, psutil.AccessDenied):

        pass



    for p in psutil.process_iter(["pid", "name", "cmdline"]):

        try:

            cmd = " ".join(p.info.get("cmdline") or [])

            if (

                p.info["pid"] not in skip

                and "python" in (p.info.get("name") or "").lower()

                and any(

                    s in cmd.lower()

                    for s in ("experiment3", "codecarbon", "run_vcm_energymap")

                )

            ):

                res.append({"pid": p.info["pid"], "cmd": cmd[:160]})

        except Exception:

            continue



    return res



def heavy_guard(action, force):

    procs = other_experiment_processes()

    if procs:

        msg = (f"une autre expÃ©rience tourne ({procs}) : '{action}' consomme du CPU et FAUSSERAIT sa mesure d'Ã©nergie "

               f"(compteur RAPL du package entier). Attendez sa fin" + (" (--force passÃ© : poursuite Ã  vos risques)" if force else

                                                                         " ou utilisez --force sous votre responsabilitÃ©."))

        if not force:

            sys.exit(f"[REFUSÃ‰] {msg}")

        print(f"[ATTENTION] {msg}")

    elif procs is None:

        print("[ATTENTION] psutil absent : impossible de vÃ©rifier qu'aucune autre expÃ©rience ne tourne.")





def verify_input_files(R, inputs_dir):

    """VÃ©rifie sur les FICHIERS que la rÃ©solution demandÃ©e est bien celle des images qui alimenteront le codec."""

    from PIL import Image

    bad, v = [], R["video"]

    for i in range(R["frames_count"]):

        f = xc.frame_path(inputs_dir, v["prefix"], v["start_index"] + i)

        try:

            with Image.open(f) as im:

                if im.size != (R["W"], R["H"]):

                    bad.append(f"{os.path.basename(f)}: {im.size[0]}x{im.size[1]}")

        except Exception as e:

            bad.append(f"{os.path.basename(f)}: {e!r}")

    return bad





def probe_config(R, a, M):

    """Essai RÃ‰EL du codec (aucune Ã©nergie mesurÃ©e) sur les `probe_frames` premiÃ¨res images : charge le checkpoint,

    encode puis dÃ©code, observe I/P via les Ã©tapes du profiler, contrÃ´le la taille dÃ©codÃ©e, relÃ¨ve bpp et PSNR

    (information sur le checkpoint, SANS hypothÃ¨se sur un niveau de qualitÃ©)."""

    import tempfile

    import numpy as np

    from PIL import Image

    from torchvision.transforms import ToTensor

    tbp, gop, W, H = M["tbp"], a.gop, R["W"], R["H"]

    checks, rep = [], {"frames": []}



    def add(check, status, detail):

        checks.append({"check": check, "status": status, "detail": detail})

    k = max(1, min(int(R["validation"]["probe_frames"]), a.no_frames))

    try:

        enc = M["BaseLayerCodec"]("enc", root=a.root, closed_gop=a.closed_gop)

        rep["checkpoint_load_return"] = jsonable(enc.load_checkpoint(a.checkpoint_file))

        dec = M["BaseLayerCodec"]("dec", root=a.root, closed_gop=a.closed_gop)

        dec.load_checkpoint(a.checkpoint_file)

        add("checkpoint chargÃ© par le codec (compatible avec le modÃ¨le)", xc.OK, f"{Path(a.checkpoint_file).name}")

    except Exception as e:

        add("checkpoint chargÃ© par le codec (compatible avec le modÃ¨le)", xc.FAIL, f"{type(e).__name__}: {e}")

        return checks, rep

    pe, pd = M["Profiler"](), M["Profiler"]()

    recs, exp_types, obs_enc, obs_dec = [], xc.expected_types(k, gop), [], []

    try:

        with pe.phase("measured"):

            for i in range(k):

                path = tbp._frame_path(a.inp_path, a.prefix, a.start_index + i)

                x = ToTensor()(Image.open(path).convert("RGB")).unsqueeze(0)

                with pe.frame(i, exp_types[i], "enc"):

                    r = enc.encode_frame(x, i, gop, pe)

                obs_enc.append(observed_frame_type(pe, "enc", i))

                recs.append((r["payload"], r["ranges"], {kk: tuple(v[1:]) for kk, v in r["shapes"].items()}))

                rep["frames"].append({"frame": i, "expected": exp_types[i], "observed_enc": obs_enc[-1],

                                      "bytes": len(r["payload"]), "bpp": 8 * len(r["payload"]) / (W * H),

                                      "bitrate_payload_bps_at_fps": 8 * len(r["payload"]) * a.fps})

        add("GOP acceptÃ© par le codec (encodage)", xc.OK, f"GOP={gop}, {k} image(s) encodÃ©e(s)")

    except Exception as e:

        add("GOP acceptÃ© par le codec (encodage)", xc.FAIL, f"{type(e).__name__}: {e}")

        return checks, rep

    try:

        shapes = {}

        for _, _, sh in recs:

            shapes.update(sh)

        with pd.phase("measured"):

            for i, (pl, rg, _) in enumerate(recs):

                with pd.frame(i, exp_types[i], "dec"):

                    out = dec.decode_frame(pl, rg, i, gop, shapes, (H, W), pd)

                obs_dec.append(observed_frame_type(pd, "dec", i))

                with tempfile.TemporaryDirectory() as td:

                    tp = os.path.join(td, "r.png")

                    tbp._save_png(out, tp)

                    with Image.open(tp) as im:

                        size = im.size

                        rec_arr = np.asarray(im.convert("RGB"), dtype=np.float64)

                with Image.open(tbp._frame_path(a.inp_path, a.prefix, a.start_index + i)) as im0:

                    src = np.asarray(im0.convert("RGB"), dtype=np.float64)

                mse = float(((rec_arr - src) ** 2).mean()) if rec_arr.shape == src.shape else float("nan")

                rep["frames"][i].update({"observed_dec": obs_dec[-1], "decoded_size": f"{size[0]}x{size[1]}",

                                         "psnr_db": 10 * math.log10(255 ** 2 / mse) if mse > 0 else float("inf")

                                         if mse == mse else float("nan")})

        add("GOP acceptÃ© par le codec (dÃ©codage)", xc.OK, "dÃ©codage sÃ©quentiel rÃ©ussi")

    except Exception as e:

        add("GOP acceptÃ© par le codec (dÃ©codage)", xc.FAIL, f"{type(e).__name__}: {e}")

        return checks, rep

    bad = [f for f in rep["frames"] if f["decoded_size"] != f"{W}x{H}"]

    add("rÃ©solution appliquÃ©e (taille dÃ©codÃ©e)", xc.FAIL if bad else xc.OK,

        f"{bad[0]['decoded_size']} != {W}x{H}" if bad else f"toutes les images dÃ©codÃ©es font {W}x{H}")

    mism = [(i, exp_types[i], obs_enc[i], obs_dec[i]) for i in range(k)

            if any(o in ("I", "P") and o != exp_types[i] for o in (obs_enc[i], obs_dec[i]))]

    unk = [i for i in range(k) if "?" in (obs_enc[i], obs_dec[i])]

    add("structure I/P rÃ©ellement produite = GOP", xc.FAIL if mism else (xc.WARN if unk else xc.OK),

        f"attendu {''.join(exp_types)} ; observÃ© enc {''.join(obs_enc)} / dec {''.join(obs_dec)}" +

        (f" ; INCOHÃ‰RENCES (img, attendu, enc, dec) : {mism}" if mism else "") +

        (" ; type inconnu (aucune Ã©tape) sur " + str(unk) if unk else ""))

    return checks, rep





def build_trace(R, plan, checks, ckpt_report, probe_report):

    return jsonable({

        "config_id": R["id"], "config_file": R["config_file"], "config_sha256": R["config_sha256"],

        "results_dirname": R["paths"]["dirname"], "resolved_parameters": {k: R[k] for k in (

            "gop", "resolution", "checkpoint", "ckpt_id", "frames_count", "repeats", "video", "codec", "resize",

            "detector", "energy", "measurement", "validation", "estimate", "limits")},

        "gop_requested": R["gop"], "expected_frame_types": xc.expected_types(R["frames_count"], R["gop"]),

        "resolution_requested": R["resolution"], "fps": R["fps"], "fps_assumed": R["fps_assumed"],

        "video": {**R["video"], "n_frames": R["frames_count"], "source_dir": R["paths"]["frames_dir"],

                  "source_resolution": plan.get("source_resolution"), "input_action": plan.get("action"),

                  "inputs_dir_used": plan.get("inputs_dir"), "resize_method": R["resize"]["method"] if plan.get("action") == "resize" else None,

                  "inputs_sha256": plan.get("inputs_sha256"), "cache_files_created": plan.get("created"),

                  "cache_files_reused": plan.get("reused")},

        "checkpoint": {"name": R["checkpoint"], "id": R["ckpt_id"], "file": R["paths"]["checkpoint_file"],

                       "inspection": ckpt_report,

                       "note": "aucune hypothÃ¨se n'est faite sur une signification de qualitÃ© de base_k ; voir "

                               "config_like_fields et probe_report (bpp/PSNR observÃ©s)"},

        "detector": R["detector"], "detector_hash": R["detector_hash"],

        "energy_config": R["energy"], "libraries": library_versions(),

        "validation_checks": checks, "probe_report": probe_report})





def validate_ids(cfg, ids, deep, force_inputs=False):

    """Validation statique (+ profonde) de une ou plusieurs expÃ©riences + contrÃ´les croisÃ©s. Ã‰crit le rapport dans

    <results_group>/_validation/ (jamais dans un dossier de rÃ©sultats d'expÃ©rience). Retourne (Rs, rapports, echec)."""

    root = Path(__file__).resolve().parent

    Rs, reports, cache, fail = [], {}, {}, False

    for i in ids:

        R = xc.resolve(cfg, i, root)

        ch = xc.static_checks(R, deep=deep, ckpt_cache=cache)

        reports[i] = ch

        Rs.append(R)

        xc.print_checks(f"{i} -> {R['paths']['dirname']}", ch)

        fail = fail or xc.has_fail(ch)

    cross = xc.cross_checks(Rs, deep=deep, ckpt_cache=cache) if len(Rs) > 1 or deep else []

    if cross:

        xc.print_checks("contrÃ´les croisÃ©s", cross)

        fail = fail or xc.has_fail(cross)

    reports["_cross"] = cross

    vdir = Path(Rs[0]["paths"]["results_root"]) / Rs[0]["paths"]["results_group"] / "_validation"

    vdir.mkdir(parents=True, exist_ok=True)



    stamp = time.strftime("%Y%m%d_%H%M%S")

    base_name = f"validation_{stamp}_ALL{len(ids)}"

    rp = vdir / f"{base_name}.json"

    suffix = 1

    while rp.exists():

        rp = vdir / f"{base_name}_{suffix}.json"

        suffix += 1

    dump_json(rp, {"ids": ids, "deep": deep, "failed": fail, "checks": reports,

                   "checkpoint_reports": cache, "config_sha256": cfg["_sha256"]})

    print(f"\nRapport de validation : {rp}")

    return Rs, reports, cache, fail





def prepare_and_probe(R, probe, cache):

    """PrÃ©pare les entrÃ©es (cache redimensionnÃ©), vÃ©rifie la rÃ©solution sur fichiers, option : essai rÃ©el du codec."""

    plan = xc.prepare_inputs(R, execute=True)

    if plan["inputs_dir"] is None:

        sys.exit("[ERREUR] aucune image source exploitable")

    bad = verify_input_files(R, plan["inputs_dir"])

    checks = [{"check": "rÃ©solution appliquÃ©e sur les fichiers d'entrÃ©e", "status": xc.FAIL if bad else xc.OK,

               "detail": f"{bad[:5]}" if bad else f"{R['frames_count']} images {R['resolution']} dans {plan['inputs_dir']}"

               + (f" ({len(plan['created'])} crÃ©Ã©es, {len(plan['reused'])} rÃ©utilisÃ©es)" if plan["action"] == "resize" else "")}]

    probe_report = None

    if probe and not bad:

        M = load_modules()

        problems = check_api(M)

        if problems:

            sys.exit(f"[ERREUR] API : {problems}")

        a = xc.to_namespace(R, plan["inputs_dir"])

        M["torch"].set_num_threads(a.threads)

        pc, probe_report = probe_config(R, a, M)

        checks += pc

    xc.print_checks(f"{R['id']} : prÃ©paration des entrÃ©es{' + essai rÃ©el du codec' if probe else ''}", checks)

    return plan, checks, probe_report





def batch_run(cfg, ids, args):

    root = Path(__file__).resolve().parent

    Rs, _, cache, fail = validate_ids(cfg, ids, deep=True)

    if fail:

        sys.exit("\n[ARRÃŠT] la validation a Ã©chouÃ© : AUCUNE configuration n'a Ã©tÃ© lancÃ©e.")

    tot = sum(R["_estimated_seconds"] for R in Rs) + (len(Rs) - 1) * float(cfg.get("batch", {}).get("cooldown_between_configs_s", 60))

    print("\nPLAN DU LOT (ordre d'exÃ©cution, aucune autre combinaison) :")

    for R in Rs:

        print(f"  {R['id']:<4} GOP {R['gop']:<3} {R['resolution']:<8} {R['checkpoint']:<8} -> {R['paths']['dirname']}")

    print(f"DurÃ©e estimÃ©e totale (grossiÃ¨re) : {hms(tot)}")

    bdir = Path(Rs[0]["paths"]["results_root"]) / Rs[0]["paths"]["results_group"] / f"_batch_{time.strftime('%Y%m%d_%H%M%S')}"

    bdir.mkdir(parents=True, exist_ok=False)

    cooldown = float(cfg.get("batch", {}).get("cooldown_between_configs_s", 60))

    stop = bool(cfg.get("batch", {}).get("stop_on_failure", True))

    rows = []

    for n, R in enumerate(Rs):

        cmd = [sys.executable, str(Path(__file__).resolve()), "--config", cfg["_file"], "--id", R["id"], "--run"]

        if args.probe:

            cmd.append("--probe")

        if args.force:

            cmd.append("--force")

        env = dict(os.environ, VCM_BATCH_PARENT=str(os.getpid()))

        print(f"\n{'=' * 80}\n[LOT {n + 1}/{len(Rs)}] {R['id']} : {' '.join(cmd[2:])}\n{'=' * 80}", flush=True)

        t0 = time.time()

        rc = subprocess.call(cmd, env=env, cwd=str(root))

        status = None

        try:

            status = json.load(open(Path(R["paths"]["out_dir"]) / "summary.json", encoding="utf-8")).get("status")

        except Exception:

            pass

        rows.append({"id": R["id"], "dirname": R["paths"]["dirname"], "out_dir": R["paths"]["out_dir"], "return_code": rc,

                     "status": status, "elapsed_s": time.time() - t0})

        dump_json(bdir / "batch_summary.json", {"ids": ids, "config_sha256": cfg["_sha256"], "runs": rows})

        write_csv(bdir / "batch_summary.csv", rows)

        if rc != 0 and stop:

            print(f"[LOT] {R['id']} en Ã©chec (code {rc}) : arrÃªt du lot (stop_on_failure).")

            break

        if n < len(Rs) - 1 and cooldown > 0:

            print(f"[LOT] pause thermique {cooldown:g} s", flush=True)

            time.sleep(cooldown)

    print(f"\nRÃ©sumÃ© du lot : {bdir / 'batch_summary.json'}")

    sys.exit(0 if all(r["return_code"] == 0 for r in rows) and len(rows) == len(Rs) else 1)





def main():

    ap = argparse.ArgumentParser(

        description="VCM-EnergyMap exp.3 : moteur Ã©nergÃ©tique V6.1, configuration expÃ©rimentale V5.1 "

                    "pilotÃ©e par experiment_config_v51.yaml. "

                    "SANS action (--run / --batch / --probe / --check_energy) : validation statique uniquement.")

    ap.add_argument("--config", default=str(ROOT / "experiment_config_v51.yaml"))

    ap.add_argument("--list", action="store_true", help="liste les expÃ©riences du YAML")

    ap.add_argument("--id", help="expÃ©rience unique (ex. C1)")

    ap.add_argument("--ids", help="liste explicite pour --batch ou --validate (ex. C1,C2,C3)")

    ap.add_argument("--deep", action="store_true", help="validation profonde : inspection torch des checkpoints (plus lourd)")

    ap.add_argument("--probe", action="store_true",

                    help="essai RÃ‰EL du codec sur quelques images, sans Ã©nergie (GOP, I/P, checkpoint, rÃ©solution dÃ©codÃ©e)")

    ap.add_argument("--run", action="store_true", help="mode individuel : lance l'expÃ©rience --id")

    ap.add_argument("--batch", action="store_true", help="mode lot : lance successivement les expÃ©riences de --ids")

    ap.add_argument("--dry_run", action="store_true", help="avec --run : plan + vÃ©rification d'API du moteur, sans mesure")

    ap.add_argument("--check_energy", action="store_true", help="teste uniquement la collecte d'Ã©nergie (sans codec)")

    ap.add_argument("--check_seconds", type=float, default=20.0)

    ap.add_argument("--force", action="store_true", help="outrepasse le refus si une autre expÃ©rience tourne (dÃ©conseillÃ©)")

    args = ap.parse_args()

    try:

        cfg = xc.load_config(args.config)

    except xc.ConfigError as e:

        sys.exit(f"[ERREUR] {e}")

    root = Path(__file__).resolve().parent

    if args.list:

        print(f"{'id':<5}{'actif':<7}{'GOP':<5}{'rÃ©solution':<12}{'checkpoint':<12}dossier")

        for e in cfg["experiments"]:

            R = xc.resolve(cfg, e["id"], root)

            print(f"{e['id']:<5}{str(e.get('enabled', True)):<7}{R['gop']:<5}{R['resolution']:<12}{R['checkpoint']:<12}{R['paths']['dirname']}")

        return

    ids = [s.strip() for s in args.ids.split(",")] if args.ids else ([args.id] if args.id else [])

    try:

        if args.check_energy:

            R = xc.resolve(cfg, ids[0] if ids else cfg["experiments"][0]["id"], root)

            heavy_guard("--check_energy", args.force)

            a = xc.to_namespace(R, R["paths"]["frames_dir"], {"check_seconds": args.check_seconds})

            sys.exit(check_energy(a))

        if args.batch:

            if not ids:

                sys.exit("[ERREUR] --batch exige --ids C1,C2,... (aucune combinaison n'est lancÃ©e automatiquement)")

            disabled = [i for i in ids if not next(e for e in cfg["experiments"] if e["id"] == i).get("enabled", True)]

            if disabled:

                sys.exit(f"[ERREUR] expÃ©riences dÃ©sactivÃ©es dans le YAML : {disabled}")

            heavy_guard("--batch", args.force)

            batch_run(cfg, ids, args)

            return

        if not ids:

            sys.exit("[ERREUR] prÃ©cisez --id Cx (ou --ids pour valider plusieurs expÃ©riences) ; --list pour les voir")

        deep = args.deep or args.probe or args.run

        if deep or args.run:

            heavy_guard("validation profonde / essai / exÃ©cution", args.force)

        Rs, reports, cache, fail = validate_ids(cfg, ids, deep=deep)

        if fail:

            sys.exit("\n[Ã‰CHEC] validation : corrigez le YAML ou l'environnement (rien n'a Ã©tÃ© lancÃ©).")

        if not (args.probe or args.run):

            print("\nValidation statique OK. Rien n'a Ã©tÃ© lancÃ©. Ã‰tapes suivantes : --deep, --probe, puis --run.")

            return

        if len(Rs) != 1:

            sys.exit("[ERREUR] --probe / --run : une seule expÃ©rience (--id)")

        R = Rs[0]

        plan, pchecks, probe_report = prepare_and_probe(R, args.probe, cache)

        if xc.has_fail(pchecks):

            sys.exit("\n[Ã‰CHEC] prÃ©paration/essai : l'expÃ©rience n'est pas lancÃ©e.")

        if not args.run:

            if args.probe and probe_report:

                from datetime import datetime

                import csv



                out_dir = Path(R["paths"]["results_root"]) / R["paths"]["results_group"] / "_bitrate_probes"

                out_dir.mkdir(parents=True, exist_ok=True)



                report = {

                    "config_id": R["id"],

                    "checkpoint": R["checkpoint"],

                    "gop": R["gop"],

                    "resolution": f"{R['W']}x{R['H']}",

                    "fps": R["fps"],

                    "fps_assumed": R["fps_assumed"],

                    "probe_report": probe_report

                }



                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                json_path = out_dir / f"bitrate_{R['id']}_{stamp}.json"

                csv_path = out_dir / f"bitrate_{R['id']}_{stamp}.csv"



                with open(json_path, "w", encoding="utf-8") as f:

                    json.dump(jsonable(report), f, indent=2, ensure_ascii=False)



                frames = probe_report.get("frames", [])

                if frames:

                    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:

                        writer = csv.DictWriter(f, fieldnames=list(frames[0].keys()))

                        writer.writeheader()

                        writer.writerows(frames)



                print(f"\\nRapport bitrate sauvegard? : {json_path}")

                print(f"CSV des images sauvegard? : {csv_path}")



            print("\\nEssai OK (aucune ?nergie mesur?e, aucun r?sultat d'exp?rience cr??).")

            return



        a = xc.to_namespace(R, plan["inputs_dir"], {"dry_run": args.dry_run})

        mism = xc.namespace_consistency(R, a)       # une seule configuration : moteur == YAML rÃ©solu

        if mism:

            sys.exit(f"[ERREUR] incohÃ©rence entre le YAML rÃ©solu et les paramÃ¨tres du moteur : {mism}")

        trace = build_trace(R, plan, reports[R["id"]] + pchecks, cache.get(R["checkpoint"]), probe_report)

        trace["config_consistency"] = {"engine_namespace_equals_resolved_yaml": True, "mismatches": mism}

        run_experiment(a, trace)

    except xc.ConfigError as e:

        sys.exit(f"[ERREUR] {e}")





if __name__ == "__main__":

    main()







