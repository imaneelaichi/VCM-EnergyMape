# -*- coding: utf-8 -*-
"""
VCM-EnergyMap - génération des courbes codec à partir des campagnes existantes.
Ne modifie et ne supprime aucun résultat d'expérience.
Les configurations sans 8 répétitions valides et 8 images par répétition sont exclues.
"""

from pathlib import Path
from datetime import datetime
import csv
import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "VCM_EnergyMap"
CAMPAIGNS = [
    RESULTS / "exp3_v52_8f_r8_base134",
    RESULTS / "exp3_visdrone_GLOBAL_36_r8",
    RESULTS / "exp3_visdrone_GOP2_4_8_512x288_r8",
]
EXPECTED_REPEATS = 8
EXPECTED_FRAMES = 8
OUT = RESULTS / f"COURBES_CODEC_{datetime.now():%Y%m%d_%H%M%S}"

plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 220})


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def get_dataset(config_name):
    if config_name.startswith("S2_"):
        return "S2"
    if config_name.startswith("S3_"):
        return "S3"
    if config_name.startswith("S4_"):
        return "S4"
    if config_name.startswith("V5_") or "videos_5" in config_name:
        return "V5"
    return "UNKNOWN"


def get_gop_resolution_checkpoint(cfg_dir, resolved):
    gop = resolved.get("gop")
    resolution = resolved.get("resolution")
    checkpoint = resolved.get("checkpoint")
    if gop is None or resolution is None or checkpoint is None:
        name = cfg_dir.name
        mg = re.search(r"gop(\d+)|G(\d{2})", name, re.I)
        mr = re.search(r"(\d{3,4}x\d{3,4})", name)
        mc = re.search(r"base_[134]", name)
        gop = int(mg.group(1) or mg.group(2)) if mg else None
        resolution = mr.group(1) if mr else ""
        checkpoint = mc.group(0) if mc else ""
    return int(gop), str(resolution), str(checkpoint)


def configuration_id(dataset, campaign_name, gop, resolution, checkpoint, ordinal):
    # Identifiants stables et explicites, sans collision entre campagnes.
    if campaign_name == "exp3_v52_8f_r8_base134":
        m = re.search(r"^C(\d+)_", ordinal)
        return f"V5-C{int(m.group(1)):02d}" if m else f"V5-{ordinal}"
    if campaign_name == "exp3_visdrone_GLOBAL_36_r8":
        m = re.search(r"_(C\d+)_", ordinal)
        return f"{dataset}-{m.group(1)}" if m else f"{dataset}-{ordinal}"
    # Nouvelle campagne : suffixe .2 pour distinguer les nouveaux points GOP2
    # des configurations historiques de même séquence.
    m = re.search(r"(?:G|gop)(\d+)", ordinal, re.I)
    suffix = f".{int(m.group(1))}" if m else ".new"
    key = f"{resolution}-{checkpoint}"
    # Ordinal de configuration complet conservé dans le mapping pour traçabilité.
    base = re.sub(r"[^A-Za-z0-9]+", "-", key).strip("-")
    return f"{dataset}-{base}{suffix}"


def read_config(cfg_dir, campaign_name):
    rep_file = cfg_dir / "repeat_summary.csv"
    resolved_file = cfg_dir / "config_resolved.json"
    if not rep_file.exists() or not resolved_file.exists():
        return None, "missing_repeat_summary_or_config"

    try:
        resolved = json.loads(resolved_file.read_text(encoding="utf-8"))
        df = pd.read_csv(rep_file)
    except Exception as exc:
        return None, f"read_error:{exc}"

    if "valid" in df:
        df = df[df["valid"].astype(str).str.lower().isin(["true", "1"])]
    df = df.copy()
    if "repeat" in df:
        df = df.drop_duplicates(subset=["repeat"], keep="last")
    if len(df) != EXPECTED_REPEATS:
        return None, f"valid_repeats={len(df)}"

    recon = cfg_dir / "reconstructed"
    for rep in range(EXPECTED_REPEATS):
        rep_dir = recon / f"rep{rep:02d}"
        if not rep_dir.is_dir():
            return None, f"missing_rep{rep:02d}"
        images = [p for p in rep_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        if len(images) != EXPECTED_FRAMES:
            return None, f"rep{rep:02d}_images={len(images)}"

    gop, resolution, checkpoint = get_gop_resolution_checkpoint(cfg_dir, resolved)
    dataset = get_dataset(cfg_dir.name)
    if dataset == "UNKNOWN":
        dataset = str(resolved.get("video", {}).get("name", "UNKNOWN"))
        dataset = "V5" if "videos_5" in dataset else dataset.replace("VisDrone_", "").split("_")[0]

    id_ = configuration_id(dataset, campaign_name, gop, resolution,
                            checkpoint, cfg_dir.name)

    def mean_std(col):
        if col not in df:
            return np.nan, np.nan
        values = numeric(df[col]).dropna()
        if len(values) == 0:
            return np.nan, np.nan
        return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0

    metrics = {
        "configuration_id": id_,
        "configuration_folder": cfg_dir.name,
        "campaign": campaign_name,
        "dataset": dataset,
        "GOP": gop,
        "resolution": resolution,
        "checkpoint": checkpoint,
        "n_repetitions": len(df),
    }
    cols = [
        "seq_bitrate_file_bps",
        "seq_bpp_file_mean",
        "psnr_dec_png8_db_mean",
        "enc_time_sum_s",
        "dec_time_sum_s",
        "enc_energy_cpu_pkg_gross_sum_j",
        "dec_energy_cpu_pkg_gross_sum_j",
        "rep_wall_s",
    ]
    for col in cols:
        m, s = mean_std(col)
        metrics[col + "_mean"] = m
        metrics[col + "_std"] = s

    # Énergie CPU package brute de l'ensemble encodeur + décodeur par image source.
    # Une image source traverse les deux étapes : division par 8 frames, pas par 16.
    enc_e = numeric(df.get("enc_energy_cpu_pkg_gross_sum_j", pd.Series(dtype=float)))
    dec_e = numeric(df.get("dec_energy_cpu_pkg_gross_sum_j", pd.Series(dtype=float)))
    total_e_per_image = (enc_e + dec_e) / EXPECTED_FRAMES
    metrics["energy_cpu_pkg_gross_per_source_image_j_mean"] = float(total_e_per_image.mean())
    metrics["energy_cpu_pkg_gross_per_source_image_j_std"] = (
        float(total_e_per_image.std(ddof=1)) if total_e_per_image.notna().sum() > 1 else 0.0
    )
    metrics["energy_status"] = (
        ";".join(sorted(set(df.get("energy_resolution_statuses",
                                  pd.Series(["unknown"])).dropna().astype(str))))
    )
    metrics["n_energy_reportable"] = int(
        numeric(df.get("n_energy_reportable", pd.Series([0] * len(df)))).fillna(0).sum()
    )
    metrics["fps_assumed"] = bool(
        df.get("fps_assumed", pd.Series([False])).astype(str).str.lower().isin(["true", "1"]).any()
    )
    return metrics, None


def annotate_points(ax, x, y, labels):
    # Décalage alterné pour réduire les chevauchements ; l'identifiant reste visible.
    for i, (xx, yy, lab) in enumerate(zip(x, y, labels)):
        if not (np.isfinite(xx) and np.isfinite(yy)):
            continue
        offset = (4, 5 if i % 2 == 0 else -10)
        ax.annotate(str(lab), (xx, yy), xytext=offset,
                    textcoords="offset points", fontsize=6, alpha=0.9)


def save_scatter(df, xcol, ycol, xlabel, ylabel, title, filename, yerr=None):
    data = df[np.isfinite(df[xcol]) & np.isfinite(df[ycol])].copy()
    if data.empty:
        print(f"[INFO] Pas de données pour {filename}")
        return
    fig, ax = plt.subplots(figsize=(13, 8))
    markers = {2: "o", 4: "s", 8: "^"}
    for gop in sorted(data["GOP"].dropna().unique()):
        part = data[data["GOP"] == gop]
        ax.scatter(part[xcol], part[ycol], marker=markers.get(int(gop), "o"),
                   s=48, label=f"GOP {gop}", alpha=0.85)
        annotate_points(ax, part[xcol].to_numpy(), part[ycol].to_numpy(),
                        part["configuration_id"].tolist())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(title="Structure")
    fig.tight_layout()
    fig.savefig(OUT / filename, bbox_inches="tight")
    plt.close(fig)


def component_export(df_configs):
    rows = []
    for _, cfg in df_configs.iterrows():
        path = (RESULTS / cfg["campaign"] / cfg["configuration_folder"]
                / "component_stats_by_type.csv")
        if not path.exists():
            continue
        try:
            comp = pd.read_csv(path)
        except Exception:
            continue
        if "repeat_valid" in comp:
            comp = comp[comp["repeat_valid"].astype(str).str.lower().isin(["true", "1"])]
        comp.insert(0, "configuration_id", cfg["configuration_id"])
        comp.insert(1, "dataset", cfg["dataset"])
        comp.insert(2, "GOP", cfg["GOP"])
        rows.extend(comp.to_dict("records"))
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "decomposition_composants_brute.csv",
                                  index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    records, excluded = [], []
    for campaign in CAMPAIGNS:
        if not campaign.is_dir():
            excluded.append({"campaign": campaign.name, "configuration": "",
                             "reason": "campaign_directory_missing"})
            continue
        for cfg in sorted(p for p in campaign.iterdir() if p.is_dir()):
            if not (cfg / "reconstructed").is_dir():
                continue
            result, reason = read_config(cfg, campaign.name)
            if result is None:
                excluded.append({"campaign": campaign.name,
                                 "configuration": cfg.name, "reason": reason})
            else:
                records.append(result)

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("Aucune configuration complète n'a été retenue.")

    df = df.sort_values(["dataset", "GOP", "resolution", "checkpoint",
                        "configuration_id"])
    df.to_csv(OUT / "tableau_codec_57_configurations.csv",
              index=False, encoding="utf-8-sig")
    df[["configuration_id", "configuration_folder", "campaign", "dataset",
        "GOP", "resolution", "checkpoint", "n_repetitions"]].to_csv(
            OUT / "configuration_mapping.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(excluded).to_csv(OUT / "configurations_exclues.csv",
                                  index=False, encoding="utf-8-sig")

    save_scatter(df, "seq_bitrate_file_bps_mean", "psnr_dec_png8_db_mean_mean",
                 "Débit fichier (bit/s)", "PSNR (dB)",
                 "PSNR en fonction du débit — Base Layer",
                 "01_PSNR_vs_debit.png")
    save_scatter(df, "energy_cpu_pkg_gross_per_source_image_j_mean",
                 "psnr_dec_png8_db_mean_mean",
                 "Énergie CPU package brute par image source (J)",
                 "PSNR (dB)", "PSNR en fonction de l'énergie CPU package brute",
                 "02_PSNR_vs_energie_CPU_package.png")
    save_scatter(df, "seq_bitrate_file_bps_mean",
                 "energy_cpu_pkg_gross_per_source_image_j_mean",
                 "Débit fichier (bit/s)",
                 "Énergie CPU package brute par image source (J)",
                 "Débit en fonction de l'énergie CPU package brute",
                 "03_debit_vs_energie_CPU_package.png")

    comp = component_export(df)
    if not comp.empty:
        # Décomposition temporelle moyenne par type de composant.
        if {"component", "time_profiler_s_mean", "direction"}.issubset(comp.columns):
            t = comp.copy()
            t["time_profiler_s_mean"] = numeric(t["time_profiler_s_mean"])
            agg = (t.groupby(["direction", "component"], dropna=False)
                   ["time_profiler_s_mean"].mean().dropna().sort_values(ascending=False))
            agg.rename("mean_time_s").reset_index().to_csv(
                OUT / "decomposition_temps_moyenne_composants.csv",
                index=False, encoding="utf-8-sig")
            if not agg.empty:
                fig, ax = plt.subplots(figsize=(14, 8))
                agg.head(25).sort_values().plot(kind="barh", ax=ax)
                ax.set_xlabel("Temps moyen du composant (s)")
                ax.set_ylabel("Direction / composant")
                ax.set_title("Temps moyen par composant — agrégation descriptive")
                ax.grid(axis="x", alpha=0.25)
                fig.tight_layout()
                fig.savefig(OUT / "04_decomposition_temps_composants.png",
                            bbox_inches="tight")
                plt.close(fig)

        if {"component", "energy_cpu_pkg_gross_j_mean", "direction"}.issubset(comp.columns):
            e = comp.copy()
            e["energy_cpu_pkg_gross_j_mean"] = numeric(e["energy_cpu_pkg_gross_j_mean"])
            agg = (e.groupby(["direction", "component"], dropna=False)
                   ["energy_cpu_pkg_gross_j_mean"].mean().dropna().sort_values(ascending=False))
            agg.rename("mean_cpu_pkg_gross_j").reset_index().to_csv(
                OUT / "decomposition_energie_brute_composants.csv",
                index=False, encoding="utf-8-sig")
            if not agg.empty:
                fig, ax = plt.subplots(figsize=(14, 8))
                agg.head(25).sort_values().plot(kind="barh", ax=ax)
                ax.set_xlabel("Énergie CPU package brute moyenne (J)")
                ax.set_ylabel("Direction / composant")
                ax.set_title("Décomposition descriptive de l'énergie CPU package brute")
                ax.grid(axis="x", alpha=0.25)
                fig.tight_layout()
                fig.savefig(OUT / "05_decomposition_energie_composants.png",
                            bbox_inches="tight")
                plt.close(fig)

    report = {
        "output_directory": str(OUT),
        "complete_configurations": int(len(df)),
        "excluded_configurations": int(len(excluded)),
        "expected_repetitions_per_configuration": EXPECTED_REPEATS,
        "energy_scope": "CPU package RAPL gross only; not whole-machine energy",
        "energy_caveat": "pending_characterisation / energy_reportable=False in inspected sample",
        "fps_caveat": "FPS=30 may be assumed in bitrate calculation; inspect fps_assumed column",
        "power_curve": "Not generated: frame-level average power is not a timestamped instantaneous power trace.",
        "detection_curves": "Not generated yet; require YOLO evaluation against GT.",
    }
    (OUT / "README_generation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== GENERATION TERMINEE =====")
    print("Configurations retenues :", len(df))
    print("Configurations exclues :", len(excluded))
    print("Dossier :", OUT)
    print("Note : les courbes de détection et la puissance temporelle ne sont pas générées par ce script.")


if __name__ == "__main__":
    main()
