#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VCM-EnergyMap - analyseur post-traitement global
Lit les resultats existants. Ne lance ni codec, ni YOLO, ni mesure energetique.
Les energies par etape de profilage sont des estimations proportionnelles au temps,
et sont explicitement distinguees des energies CPU Package mesurees.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MASTER_NAME = "master_codec_yolo_96_repetitions_FIXED.csv"
REQUIRED_MASTER = {
    "config_id", "checkpoint", "gop", "resolution", "repeat", "codec_valid",
    "bitrate_file_bps", "bitrate_payload_bps", "bpp_file", "bpp_payload",
    "psnr_db", "enc_time_s", "dec_time_s", "enc_energy_gross_j",
    "dec_energy_gross_j", "codec_time_total_s", "codec_energy_gross_total_j",
    "yolo_original_detections", "yolo_original_duration_s",
    "yolo_original_energy_j", "yolo_original_power_w",
    "yolo_reconstructed_detections", "yolo_reconstructed_duration_s",
    "yolo_reconstructed_energy_j", "yolo_reconstructed_power_w",
    "yolo_images_per_mode", "yolo_status"
}
NUMERIC = [
    "gop", "repeat", "bitrate_file_bps", "bitrate_payload_bps",
    "bpp_file", "bpp_payload", "psnr_db", "enc_time_s", "dec_time_s",
    "enc_energy_gross_j", "dec_energy_gross_j", "codec_time_total_s",
    "codec_energy_gross_total_j", "yolo_original_detections",
    "yolo_original_duration_s", "yolo_original_energy_j",
    "yolo_original_power_w", "yolo_original_preprocess_s",
    "yolo_reconstructed_detections", "yolo_reconstructed_duration_s",
    "yolo_reconstructed_energy_j", "yolo_reconstructed_power_w",
    "yolo_reconstructed_preprocess_s", "yolo_images_per_mode"
]


def read_csv(path: Path) -> pd.DataFrame:
    # Les fichiers sont ecrits avec le point decimal. Ne pas utiliser le locale Windows.
    return pd.read_csv(path, encoding="utf-8-sig")


def find_master(root: Path) -> Path:
    candidates = list(root.rglob(MASTER_NAME))
    if not candidates:
        raise FileNotFoundError(
            f"Master introuvable sous {root}: {MASTER_NAME}"
        )
    # Le master FIXED est unique dans la campagne attendue.
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def numeric_cast(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "codec_valid" in df.columns:
        df["codec_valid"] = df["codec_valid"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
    return df


def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    n = pd.to_numeric(d["yolo_images_per_mode"], errors="coerce").replace(0, np.nan)
    d["codec_energy_per_frame_j"] = d["codec_energy_gross_total_j"] / n
    d["enc_energy_per_frame_j"] = d["enc_energy_gross_j"] / n
    d["dec_energy_per_frame_j"] = d["dec_energy_gross_j"] / n
    d["codec_time_per_frame_s"] = d["codec_time_total_s"] / n
    d["enc_time_per_frame_s"] = d["enc_time_s"] / n
    d["dec_time_per_frame_s"] = d["dec_time_s"] / n
    d["yolo_original_energy_per_image_j"] = d["yolo_original_energy_j"] / n
    d["yolo_reconstructed_energy_per_image_j"] = d["yolo_reconstructed_energy_j"] / n
    d["yolo_original_time_per_image_s"] = d["yolo_original_duration_s"] / n
    d["yolo_reconstructed_time_per_image_s"] = d["yolo_reconstructed_duration_s"] / n
    d["yolo_energy_delta_reconstructed_minus_original_j"] = (
        d["yolo_reconstructed_energy_per_image_j"] -
        d["yolo_original_energy_per_image_j"]
    )
    d["yolo_energy_delta_pct"] = 100 * (
        d["yolo_energy_delta_reconstructed_minus_original_j"] /
        d["yolo_original_energy_per_image_j"].replace(0, np.nan)
    )
    d["yolo_detection_count_delta"] = (
        d["yolo_reconstructed_detections"] - d["yolo_original_detections"]
    )
    d["codec_energy_j_per_mbit"] = (
        d["codec_energy_gross_total_j"] /
        (d["bitrate_payload_bps"] / 1e6).replace(0, np.nan)
    )
    return d


def summary_stats(df: pd.DataFrame, group_cols: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_repeats"] = int(g["repeat"].nunique()) if "repeat" in g else len(g)
        for m in metrics:
            x = pd.to_numeric(g[m], errors="coerce").dropna()
            row[f"{m}_mean"] = x.mean() if len(x) else np.nan
            row[f"{m}_std"] = x.std(ddof=1) if len(x) > 1 else np.nan
            row[f"{m}_median"] = x.median() if len(x) else np.nan
            mean = x.mean() if len(x) else np.nan
            row[f"{m}_cv_pct"] = (
                100 * x.std(ddof=1) / abs(mean)
                if len(x) > 1 and pd.notna(mean) and mean != 0 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def collect_profiles(root: Path, master: pd.DataFrame, out: Path):
    raw_rows = []
    missing = []
    # Les dossiers de configuration sont reperes par leur prefixe Cx_.
    config_dirs = {}
    for p in root.iterdir():
        if p.is_dir():
            m = re.match(r"^(C\d+)_", p.name)
            if m:
                config_dirs[m.group(1)] = p

    for _, mr in master.iterrows():
        cid = str(mr["config_id"])
        rep = int(mr["repeat"])
        ckpt = str(mr["checkpoint"])
        folder = config_dirs.get(cid)
        if folder is None:
            missing.append({"config_id": cid, "repeat": rep, "reason": "config_folder_missing"})
            continue
        metrics_dir = folder / "metrics"
        for direction in ("enc", "dec"):
            f = metrics_dir / f"{ckpt}_rep{rep:02d}_{direction}_profile_raw.csv"
            if not f.exists():
                missing.append({"config_id": cid, "repeat": rep, "reason": f"{direction}_profile_missing"})
                continue
            try:
                p = read_csv(f)
            except Exception as exc:
                missing.append({"config_id": cid, "repeat": rep, "reason": f"{direction}_read_error: {exc}"})
                continue
            needed = {"frame", "type", "dir", "phase", "stage", "category", "seconds"}
            if not needed.issubset(p.columns):
                missing.append({"config_id": cid, "repeat": rep, "reason": f"{direction}_schema_invalid"})
                continue
            p["seconds"] = pd.to_numeric(p["seconds"], errors="coerce")
            p["config_id"] = cid
            p["checkpoint"] = ckpt
            p["gop"] = mr["gop"]
            p["resolution"] = mr["resolution"]
            p["repeat"] = rep
            p["profile_file"] = f.name
            raw_rows.append(p)

    if not raw_rows:
        raw = pd.DataFrame(columns=[
            "frame", "type", "dir", "phase", "stage", "category", "seconds",
            "config_id", "checkpoint", "gop", "resolution", "repeat", "profile_file"
        ])
    else:
        raw = pd.concat(raw_rows, ignore_index=True)
    raw.to_csv(out / "profile_events_all_repeats.csv", index=False, encoding="utf-8-sig")

    if len(raw):
        by_stage = (
            raw.groupby(
                ["config_id", "checkpoint", "gop", "resolution", "repeat",
                 "dir", "type", "stage", "category"], dropna=False
            )["seconds"].agg(n="count", total_s="sum", mean_s="mean",
                              min_s="min", max_s="max", std_s="std")
            .reset_index()
        )
        by_stage.to_csv(out / "profile_stage_time_by_repeat.csv", index=False, encoding="utf-8-sig")
        profile_summary = summary_stats(
            by_stage, ["config_id", "dir", "type", "stage", "category"],
            ["total_s", "mean_s"]
        )
        profile_summary.to_csv(out / "profile_stage_time_summary.csv", index=False, encoding="utf-8-sig")
    else:
        by_stage = pd.DataFrame()
        profile_summary = pd.DataFrame()

    # Estimation indicative: puissance moyenne du domaine pendant enc/dec
    # appliquee aux durees profilees. L'energie reste une estimation, pas une
    # mesure instrumentee par etape. Le reliquat conserve l'energie non profilee.
    allocations = []
    if len(by_stage):
        energy_map = master.set_index(["config_id", "repeat"])
        for (cid, rep, direction), g in by_stage.groupby(["config_id", "repeat", "dir"]):
            if (cid, rep) not in energy_map.index:
                continue
            mr = energy_map.loc[(cid, rep)]
            if isinstance(mr, pd.DataFrame):
                mr = mr.iloc[0]
            energy_col = "enc_energy_gross_j" if direction == "enc" else "dec_energy_gross_j"
            time_col = "enc_time_s" if direction == "enc" else "dec_time_s"
            measured_energy = float(mr[energy_col])
            measured_time = float(mr[time_col])
            avg_power = measured_energy / measured_time if measured_time > 0 else np.nan
            profiled_time = float(g["total_s"].sum())
            for _, r in g.iterrows():
                est_e = float(r["total_s"]) * avg_power if pd.notna(avg_power) else np.nan
                allocations.append({
                    "config_id": cid, "repeat": rep, "dir": direction,
                    "type": r["type"], "stage": r["stage"], "category": r["category"],
                    "profiled_time_s": r["total_s"],
                    "measured_direction_energy_j": measured_energy,
                    "measured_direction_time_s": measured_time,
                    "direction_average_power_w": avg_power,
                    "estimated_stage_energy_j": est_e,
                    "energy_status": "ESTIMATE_uniform_average_power",
                    "profiled_time_total_s": profiled_time,
                    "profiled_time_coverage_pct": 100 * profiled_time / measured_time if measured_time > 0 else np.nan
                })
            estimated_sum = profiled_time * avg_power if pd.notna(avg_power) else np.nan
            allocations.append({
                "config_id": cid, "repeat": rep, "dir": direction,
                "type": "ALL", "stage": "UNPROFILED_RESIDUAL",
                "category": "residual_estimate",
                "profiled_time_s": max(0.0, measured_time - profiled_time),
                "measured_direction_energy_j": measured_energy,
                "measured_direction_time_s": measured_time,
                "direction_average_power_w": avg_power,
                "estimated_stage_energy_j": measured_energy - estimated_sum if pd.notna(estimated_sum) else np.nan,
                "energy_status": "ESTIMATE_uniform_average_power_residual",
                "profiled_time_total_s": profiled_time,
                "profiled_time_coverage_pct": 100 * profiled_time / measured_time if measured_time > 0 else np.nan
            })
    alloc = pd.DataFrame(allocations)
    alloc.to_csv(out / "profile_stage_energy_ESTIMATED.csv", index=False, encoding="utf-8-sig")
    if len(alloc):
        alloc_summary = summary_stats(
            alloc, ["config_id", "dir", "type", "stage", "category"],
            ["profiled_time_s", "estimated_stage_energy_j", "profiled_time_coverage_pct"]
        )
        alloc_summary.to_csv(out / "profile_stage_energy_ESTIMATED_summary.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(missing).to_csv(out / "profile_missing_or_invalid.csv", index=False, encoding="utf-8-sig")
    return raw, by_stage, alloc, missing


def make_figures(stats: pd.DataFrame, out: Path):
    figs = []
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        figs.append(name)

    s = stats.sort_values("config_id")
    x = np.arange(len(s))
    labels = s["config_id"].astype(str).tolist()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - .2, s["codec_energy_gross_total_j_mean"], .4, label="Codec total")
    ax.bar(x + .2, s["yolo_original_energy_per_image_j_mean"], .4, label="YOLO original / image")
    ax.set_xticks(x, labels); ax.set_ylabel("Energie (J; codec par lot, YOLO par image)")
    ax.set_title("Energie moyenne par configuration (unites de calcul distinctes)")
    ax.legend(); ax.grid(axis="y", alpha=.25)
    save(fig, "fig01_energy_codec_and_yolo")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.errorbar(s["bitrate_payload_bps_mean"] / 1000, s["psnr_db_mean"],
                xerr=s["bitrate_payload_bps_std"] / 1000,
                yerr=s["psnr_db_std"], fmt="o", capsize=3)
    for _, r in s.iterrows():
        ax.annotate(r["config_id"], (r["bitrate_payload_bps_mean"] / 1000, r["psnr_db_mean"]))
    ax.set_xlabel("Débit payload moyen (kbit/s)"); ax.set_ylabel("PSNR moyen (dB)")
    ax.set_title("Débit payload vs PSNR"); ax.grid(alpha=.25)
    save(fig, "fig02_bitrate_vs_psnr")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - .2, s["enc_energy_per_frame_j_mean"], .4, label="Encodage")
    ax.bar(x + .2, s["dec_energy_per_frame_j_mean"], .4, label="Décodage")
    ax.set_xticks(x, labels); ax.set_ylabel("Énergie CPU Package (J/image)")
    ax.set_title("Énergie codec par image : encodage et décodage")
    ax.legend(); ax.grid(axis="y", alpha=.25)
    save(fig, "fig03_codec_energy_per_frame")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - .2, s["yolo_original_energy_per_image_j_mean"], .4, label="Original")
    ax.bar(x + .2, s["yolo_reconstructed_energy_per_image_j_mean"], .4, label="Reconstruit")
    ax.set_xticks(x, labels); ax.set_ylabel("Énergie CPU Package (J/image)")
    ax.set_title("Énergie YOLO : images originales vs reconstruites")
    ax.legend(); ax.grid(axis="y", alpha=.25)
    save(fig, "fig04_yolo_energy_per_image")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.errorbar(x, s["codec_energy_per_frame_j_mean"],
                yerr=s["codec_energy_per_frame_j_std"], fmt="o", capsize=3, label="Codec")
    ax.set_xticks(x, labels); ax.set_ylabel("Énergie codec (J/image)")
    ax.set_title("Répétabilité de l'énergie codec (moyenne ± écart-type)")
    ax.grid(axis="y", alpha=.25); ax.legend()
    save(fig, "fig05_codec_energy_repeatability")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.errorbar(x - .08, s["yolo_original_energy_per_image_j_mean"],
                yerr=s["yolo_original_energy_per_image_j_std"], fmt="o", capsize=3, label="Original")
    ax.errorbar(x + .08, s["yolo_reconstructed_energy_per_image_j_mean"],
                yerr=s["yolo_reconstructed_energy_per_image_j_std"], fmt="s", capsize=3, label="Reconstruit")
    ax.set_xticks(x, labels); ax.set_ylabel("Énergie YOLO (J/image)")
    ax.set_title("Répétabilité de l'énergie YOLO (moyenne ± écart-type)")
    ax.grid(axis="y", alpha=.25); ax.legend()
    save(fig, "fig06_yolo_energy_repeatability")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.scatter(s["codec_energy_per_frame_j_mean"], s["psnr_db_mean"])
    for _, r in s.iterrows():
        ax.annotate(r["config_id"], (r["codec_energy_per_frame_j_mean"], r["psnr_db_mean"]))
    ax.set_xlabel("Énergie codec moyenne (J/image)"); ax.set_ylabel("PSNR moyen (dB)")
    ax.set_title("Énergie codec vs qualité PSNR"); ax.grid(alpha=.25)
    save(fig, "fig07_codec_energy_vs_psnr")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - .2, s["codec_time_per_frame_s_mean"], .4, label="Codec / image")
    ax.bar(x + .2, s["yolo_original_time_per_image_s_mean"], .4, label="YOLO original / image")
    ax.set_xticks(x, labels); ax.set_ylabel("Temps (s/image)")
    ax.set_title("Temps moyen codec et YOLO (unités par image)")
    ax.legend(); ax.grid(axis="y", alpha=.25)
    save(fig, "fig08_time_per_image")
    return figs


def main():
    ap = argparse.ArgumentParser(description="Post-traitement VCM-EnergyMap sans relancer les expériences.")
    ap.add_argument("--root", required=True, help="Dossier de campagne contenant les dossiers C1_... et le master FIXED.")
    ap.add_argument("--output", default=None, help="Dossier de sortie. Par défaut: ROOT/_COMPLETE_ANALYSIS_<horodatage>.")
    ap.add_argument("--accuracy-csv", default=None, help="CSV optionnel de métriques P/R/mAP, si déjà calculé.")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    master_path = find_master(root)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.output).resolve() if args.output else root / f"_COMPLETE_ANALYSIS_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    master = numeric_cast(read_csv(master_path))
    missing_cols = sorted(REQUIRED_MASTER - set(master.columns))
    if missing_cols:
        raise ValueError(f"Colonnes absentes du master: {missing_cols}")
    master = add_derived_metrics(master)

    # Controle qualite: repetitions, doublons, codec, YOLO
    qc = {
        "master_file": str(master_path),
        "n_rows": int(len(master)),
        "n_configs": int(master["config_id"].nunique()),
        "repeats_per_config": master.groupby("config_id")["repeat"].nunique().to_dict(),
        "duplicate_config_repeat": int(master.duplicated(["config_id", "repeat"]).sum()),
        "invalid_codec_rows": int((~master["codec_valid"]).sum()),
        "yolo_status_counts": master["yolo_status"].astype(str).value_counts().to_dict(),
        "n_energy_reportable_note": (
            "Les energies CPU Package brutes sont conservees. "
            "Le statut metrologique pending_characterisation doit rester documente."
        )
    }
    (out / "quality_control.json").write_text(json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8")

    master.to_csv(out / "master_with_derived_metrics.csv", index=False, encoding="utf-8-sig")
    metrics = [
        "bitrate_payload_bps", "bitrate_file_bps", "bpp_payload", "bpp_file", "psnr_db",
        "enc_time_s", "dec_time_s", "codec_time_total_s",
        "enc_energy_gross_j", "dec_energy_gross_j", "codec_energy_gross_total_j",
        "codec_energy_per_frame_j", "enc_energy_per_frame_j", "dec_energy_per_frame_j",
        "codec_time_per_frame_s", "enc_time_per_frame_s", "dec_time_per_frame_s",
        "yolo_original_energy_per_image_j", "yolo_reconstructed_energy_per_image_j",
        "yolo_original_time_per_image_s", "yolo_reconstructed_time_per_image_s",
        "yolo_original_power_w", "yolo_reconstructed_power_w",
        "yolo_energy_delta_reconstructed_minus_original_j", "yolo_energy_delta_pct",
        "yolo_detection_count_delta"
    ]
    stats = summary_stats(master, ["config_id", "checkpoint", "gop", "resolution"], metrics)
    stats.to_csv(out / "statistics_12_configurations.csv", index=False, encoding="utf-8-sig")

    raw, prof_by_stage, allocations, missing = collect_profiles(root, master, out)

    accuracy_status = "not_provided"
    if args.accuracy_csv:
        acc_path = Path(args.accuracy_csv).resolve()
        if not acc_path.exists():
            raise FileNotFoundError(acc_path)
        acc = read_csv(acc_path)
        acc.to_csv(out / "accuracy_metrics_imported.csv", index=False, encoding="utf-8-sig")
        accuracy_status = f"imported:{acc_path}"
    else:
        (out / "ACCURACY_METRICS_NOT_AVAILABLE.txt").write_text(
            "Aucune colonne precision, recall, mAP50 ou mAP50_95 n'existe dans le master fourni.\n"
            "Le nombre de detections YOLO n'est pas une mesure de precision.\n"
            "Aucune metrique d'exactitude n'a donc ete inventee ou estimee.\n"
            "Un CSV d'evaluation existant pourra etre ajoute avec --accuracy-csv.\n",
            encoding="utf-8"
        )

    figs = make_figures(stats, out)
    readme = [
        "VCM-EnergyMap - analyse post-traitement",
        f"Master source: {master_path}",
        f"Lignes master: {len(master)}",
        f"Configurations: {master['config_id'].nunique()}",
        f"Fichiers de profil absents/invalides: {len(missing)}",
        f"Metriques de precision: {accuracy_status}",
        "",
        "IMPORTANT - perimetre energetique:",
        "- Les energies enc/dec et YOLO viennent des mesures CPU Package brutes existantes.",
        "- Elles ne representent pas l'energie de tout le systeme.",
        "- Les energies par etape profilee sont des ESTIMATIONS basees sur la puissance moyenne",
        "  enc/dec et les durees profilees; ce ne sont pas des mesures directes par composant.",
        "- Le reliquat estime represente le temps/energie non couvert par le profilage.",
        "- Les ecarts-types/CV caracterisent la dispersion des repetitions, pas l'incertitude metrologique.",
        "- Les metriques P/R/mAP ne sont pas deduites du nombre de detections.",
        "- Les energies par image sont calculees en divisant l'energie du lot par n_images.",
        "- Le statut pending_characterisation doit etre conserve dans le rapport.",
        "",
        "Figures generees:",
        *[f"- {f}.png et {f}.pdf" for f in figs],
    ]
    (out / "README_ANALYSIS.txt").write_text("\n".join(readme), encoding="utf-8")
    print("\n=== ANALYSE TERMINEE ===")
    print(f"Master lu: {master_path}")
    print(f"Sortie: {out}")
    print(f"Lignes: {len(master)} | Configurations: {master['config_id'].nunique()}")
    print(f"Profils absents/invalides: {len(missing)}")
    print(f"Figures: {len(figs)} (PNG + PDF)")
    print("Aucune experience codec/YOLO n'a ete relancee.")


if __name__ == "__main__":
    main()
