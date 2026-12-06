# -*- coding: utf-8 -*-
"""
VCM-EnergyMap - figures du cahier des charges
- Analyse les 3 campagnes sans modifier les resultats sources.
- Ignore automatiquement les configurations qui n'ont pas 8 repetitions valides.
- Calcule la puissance moyenne par image : E_CPU_package / temps_mesure.
- Trace une execution representative avec puissance moyenne par image vs temps cumule.
- Les courbes de precision sont produites lorsque detection_metrics_by_config.csv existe.
"""

from pathlib import Path
import argparse
import json
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "VCM_EnergyMap"

CAMPAIGNS = [
    ("V52", RESULTS / "exp3_v52_8f_r8_base134"),
    ("GLOBAL", RESULTS / "exp3_visdrone_GLOBAL_36_r8"),
    ("GOP2", RESULTS / "exp3_visdrone_GOP2_4_8_512x288_r8"),
]

EXPECTED_REPEATS = 8
INCOMPLETE_HINTS = ("S3_G02_768x432_base_4",)
TARGET_PRECISION_DEFAULT = 0.80

# Palette demandee : codec bleu ; YOLO orange.
COLOR_CODEC = "#2878B5"
COLOR_YOLO = "#E68632"


def safe_float(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def safe_mean(series):
    x = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(x.mean()) if len(x) else np.nan


def parse_config(folder: Path, campaign: str):
    name = folder.name
    # Les noms de dossiers contiennent typiquement gopX, resolution et checkpoint.
    m_gop = re.search(r"gop(\d+)", name, re.I)
    m_res = re.search(r"(\d{3,4}x\d{3,4})", name, re.I)
    m_ckpt = re.search(r"(base_[134])", name, re.I)
    gop = int(m_gop.group(1)) if m_gop else np.nan
    resolution = m_res.group(1) if m_res else ""
    checkpoint = m_ckpt.group(1) if m_ckpt else ""
    seq = "V5" if ("videos_5" in name.lower() or name.startswith("C")) else ""
    for candidate in ("S2", "S3", "S4", "V5"):
        if candidate in name:
            seq = candidate
            break
    return {
        "campaign": campaign,
        "folder": folder,
        "folder_name": name,
        "gop": gop,
        "resolution": resolution,
        "checkpoint": checkpoint,
        "sequence": seq,
    }


def read_config(folder: Path, campaign: str):
    repeat_path = folder / "repeat_summary.csv"
    if not repeat_path.exists():
        return None
    try:
        rep = pd.read_csv(repeat_path)
    except Exception as exc:
        warnings.warn(f"Lecture impossible {repeat_path}: {exc}")
        return None

    if "valid" in rep.columns:
        valid = rep[rep["valid"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    else:
        valid = rep.copy()

    # On exige 8 repetitions completes. Les donnees incompletes restent sur disque.
    if len(valid) < EXPECTED_REPEATS:
        return None
    valid = valid.head(EXPECTED_REPEATS)

    meta = parse_config(folder, campaign)
    row = dict(meta)
    row["n_repeats"] = len(valid)
    row["bitrate_file_bps"] = safe_mean(valid.get("seq_bitrate_file_bps", pd.Series(dtype=float)))
    row["bitrate_payload_bps"] = safe_mean(valid.get("seq_bitrate_payload_bps", pd.Series(dtype=float)))
    row["bpp_file_mean"] = safe_mean(valid.get("seq_bpp_file_mean", pd.Series(dtype=float)))
    row["psnr_db"] = safe_mean(valid.get("psnr_dec_png8_db_mean", pd.Series(dtype=float)))
    enc_e = pd.to_numeric(valid.get("enc_energy_cpu_pkg_gross_sum_j", np.nan), errors="coerce")
    dec_e = pd.to_numeric(valid.get("dec_energy_cpu_pkg_gross_sum_j", np.nan), errors="coerce")
    enc_t = pd.to_numeric(valid.get("enc_time_sum_s", np.nan), errors="coerce")
    dec_t = pd.to_numeric(valid.get("dec_time_sum_s", np.nan), errors="coerce")
    row["enc_energy_j_mean"] = safe_mean(enc_e)
    row["dec_energy_j_mean"] = safe_mean(dec_e)
    row["vcm_energy_j_per_frame"] = safe_mean(enc_e + dec_e) / 8.0
    row["enc_time_s_mean"] = safe_mean(enc_t)
    row["dec_time_s_mean"] = safe_mean(dec_t)
    row["vcm_time_s_per_frame"] = safe_mean(enc_t + dec_t) / 8.0
    row["vcm_power_w_mean"] = (
        (row["enc_energy_j_mean"] + row["dec_energy_j_mean"]) /
        (row["enc_time_s_mean"] + row["dec_time_s_mean"])
        if np.isfinite(row["enc_time_s_mean"] + row["dec_time_s_mean"])
        and (row["enc_time_s_mean"] + row["dec_time_s_mean"]) > 0 else np.nan
    )
    row["energy_status"] = (
        ";".join(sorted(set(str(x) for x in valid.get("energy_resolution_statuses", pd.Series(dtype=str)).dropna())))
        if "energy_resolution_statuses" in valid.columns else "unknown"
    )
    row["config_dir"] = str(folder)
    return row


def build_inventory():
    rows = []
    for campaign, root in CAMPAIGNS:
        if not root.exists():
            print(f"[AVERTISSEMENT] Campagne absente : {root}")
            continue
        for repeat_file in root.rglob("repeat_summary.csv"):
            folder = repeat_file.parent
            if any(hint in folder.name for hint in INCOMPLETE_HINTS):
                print(f"[EXCLUE - configuration incomplete connue] {folder.name}")
                continue
            row = read_config(folder, campaign)
            if row is not None:
                rows.append(row)
            else:
                print(f"[EXCLUE - moins de 8 repetitions valides] {folder.name}")

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Aucune configuration complete trouvee.")

    # Ordre stable : campagnes historiques, puis nouvelles configurations GOP2.
    campaign_order = {"V52": 0, "GLOBAL": 1, "GOP2": 2}
    df["_order"] = df["campaign"].map(campaign_order).fillna(9)
    df = df.sort_values(["_order", "sequence", "gop", "resolution", "checkpoint", "folder_name"]).reset_index(drop=True)

    ids = []
    base_n = 0
    gop2_n = 0
    for _, r in df.iterrows():
        if r["campaign"] == "GOP2":
            gop2_n += 1
            ids.append(f"C{gop2_n:02d}.2")
        else:
            base_n += 1
            ids.append(f"C{base_n:02d}")
    df["curve_id"] = ids
    df.drop(columns=["_order"], inplace=True)
    return df


def add_yolo_metrics(df, metrics_path):
    # Fichier attendu : une ligne par config, metriques YOLO sur images reconstruites.
    if not metrics_path.exists():
        print("\n[INFO] Courbes de precision en attente : detection_metrics_by_config.csv absent.")
        print("Le script d'evaluation YOLO multi-configurations devra le produire.")
        df["precision"] = np.nan
        df["recall"] = np.nan
        df["f1"] = np.nan
        df["map50"] = np.nan
        df["map50_95"] = np.nan
        return df
    met = pd.read_csv(metrics_path)
    key = "config_dir" if "config_dir" in met.columns else None
    if key is None:
        raise ValueError("detection_metrics_by_config.csv doit contenir config_dir.")
    cols = [c for c in ["precision", "recall", "f1", "map50", "map50_95"] if c in met.columns]
    return df.merge(met[[key] + cols], on="config_dir", how="left")


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_codec_curves(df, outdir):
    # Débit et PSNR
    plt.figure(figsize=(11, 7))
    for gop, part in df.groupby("gop", dropna=False):
        plt.scatter(part["bitrate_file_bps"] / 1e6, part["psnr_db"], label=f"GOP {gop}", s=55)
        for _, r in part.iterrows():
            if np.isfinite(r["bitrate_file_bps"]) and np.isfinite(r["psnr_db"]):
                plt.annotate(r["curve_id"], (r["bitrate_file_bps"] / 1e6, r["psnr_db"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("Débit fichier (Mbit/s)")
    plt.ylabel("PSNR reconstruction (dB)")
    plt.title("Qualité vidéo (PSNR) vs débit")
    plt.grid(True, alpha=.25)
    plt.legend()
    savefig(outdir / "01_psnr_vs_debit.png")

    # Energie VCM par image
    plt.figure(figsize=(11, 7))
    for gop, part in df.groupby("gop", dropna=False):
        plt.scatter(part["bitrate_file_bps"] / 1e6, part["vcm_energy_j_per_frame"], label=f"GOP {gop}", s=55)
        for _, r in part.iterrows():
            if np.isfinite(r["bitrate_file_bps"]) and np.isfinite(r["vcm_energy_j_per_frame"]):
                plt.annotate(r["curve_id"], (r["bitrate_file_bps"] / 1e6, r["vcm_energy_j_per_frame"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("Débit fichier (Mbit/s)")
    plt.ylabel("Énergie CPU package VCM (J/image source)")
    plt.title("Énergie CPU package par image vs débit")
    plt.grid(True, alpha=.25)
    plt.legend()
    savefig(outdir / "02_energie_vcm_par_image_vs_debit.png")

    # Temps et puissance moyenne par config
    plt.figure(figsize=(11, 7))
    x = np.arange(len(df))
    plt.bar(x - .2, df["enc_time_s_mean"], width=.4, label="Encodage")
    plt.bar(x + .2, df["dec_time_s_mean"], width=.4, label="Décodage")
    plt.xticks(x, df["curve_id"], rotation=90, fontsize=7)
    plt.ylabel("Temps moyen par répétition (s)")
    plt.title("Temps moyen d'encodage et de décodage par configuration")
    plt.legend()
    plt.grid(axis="y", alpha=.25)
    savefig(outdir / "03_temps_encodage_decodage.png")

    plt.figure(figsize=(11, 7))
    plt.scatter(df["bitrate_file_bps"] / 1e6, df["vcm_power_w_mean"], s=55)
    for _, r in df.iterrows():
        if np.isfinite(r["bitrate_file_bps"]) and np.isfinite(r["vcm_power_w_mean"]):
            plt.annotate(r["curve_id"], (r["bitrate_file_bps"] / 1e6, r["vcm_power_w_mean"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("Débit fichier (Mbit/s)")
    plt.ylabel("Puissance moyenne CPU package (W)")
    plt.title("Puissance moyenne VCM vs débit")
    plt.grid(True, alpha=.25)
    savefig(outdir / "04_puissance_moyenne_vs_debit.png")


def plot_decomposition(df, outdir):
    all_rows = []
    for _, cfg in df.iterrows():
        p = Path(cfg["config_dir"]) / "component_stats_by_type.csv"
        if not p.exists():
            continue
        try:
            comp = pd.read_csv(p)
        except Exception:
            continue
        comp = comp[comp["row_kind"].astype(str).str.lower() != "frame_total"].copy()
        for col in ["time_profiler_s_mean", "energy_cpu_pkg_gross_j_mean", "n_frames", "n_repeats"]:
            if col in comp.columns:
                comp[col] = pd.to_numeric(comp[col], errors="coerce")
        comp["curve_id"] = cfg["curve_id"]
        all_rows.append(comp)
    if not all_rows:
        print("[AVERTISSEMENT] Aucun fichier component_stats_by_type.csv exploitable.")
        return
    comp_all = pd.concat(all_rows, ignore_index=True)
    comp_all.to_csv(outdir / "composants_toutes_configurations.csv", index=False, encoding="utf-8-sig")

    # Configuration representative = médiane du temps VCM.
    rep_idx = (df["vcm_time_s_per_frame"] - df["vcm_time_s_per_frame"].median()).abs().idxmin()
    rep = df.loc[rep_idx]
    rep_comp = comp_all[comp_all["curve_id"] == rep["curve_id"]].copy()

    for direction, label in [("enc", "Encodage"), ("dec", "Décodage")]:
        sub = rep_comp[rep_comp["direction"].astype(str).str.lower() == direction].copy()
        if sub.empty:
            continue
        # Moyennes par image et type; les composants sont gardés séparés.
        sub["component_label"] = sub["type"].astype(str) + " - " + sub["component"].astype(str)
        sub = sub.sort_values("energy_cpu_pkg_gross_j_mean", ascending=True)
        plt.figure(figsize=(12, max(6, .28 * len(sub))))
        plt.barh(sub["component_label"], sub["time_profiler_s_mean"], color=COLOR_CODEC)
        plt.xlabel("Temps moyen par image de ce type (s)")
        plt.title(f"Décomposition du temps - {label} - {rep['curve_id']}")
        plt.grid(axis="x", alpha=.25)
        savefig(outdir / f"05_decomposition_temps_{direction}_{rep['curve_id']}.png")

        plt.figure(figsize=(12, max(6, .28 * len(sub))))
        plt.barh(sub["component_label"], sub["energy_cpu_pkg_gross_j_mean"], color=COLOR_CODEC)
        plt.xlabel("Énergie CPU package moyenne par image de ce type (J)")
        plt.title(f"Décomposition de l'énergie brute - {label} - {rep['curve_id']}")
        plt.grid(axis="x", alpha=.25)
        savefig(outdir / f"06_decomposition_energie_{direction}_{rep['curve_id']}.png")

    return rep


def plot_power_trace(rep, outdir):
    if rep is None:
        return
    folder = Path(rep["config_dir"])
    fm = pd.read_csv(folder / "frame_measurements.csv")
    fm = fm[
        (fm["row_kind"].astype(str) == "frame_total") &
        (fm["phase"].astype(str) == "measured")
    ].copy()
    for c in ["repeat", "frame_ordinal", "time_task_s", "energy_cpu_pkg_gross_j", "power_cpu_pkg_avg_w"]:
        if c in fm.columns:
            fm[c] = pd.to_numeric(fm[c], errors="coerce")
    fm = fm[fm["direction"].isin(["enc", "dec"])].copy()
    if fm.empty:
        print("[AVERTISSEMENT] Pas de lignes frame_total measured pour la courbe de puissance.")
        return
    # Répétition dont le temps total est le plus proche de la médiane.
    totals = fm.groupby("repeat")["time_task_s"].sum()
    chosen_repeat = (totals - totals.median()).abs().idxmin()
    run = fm[fm["repeat"] == chosen_repeat].copy()
    run = run.sort_values(["direction", "frame_ordinal"])
    run["power_calculated_w"] = run["energy_cpu_pkg_gross_j"] / run["time_task_s"].replace(0, np.nan)
    run["power_used_w"] = run["power_cpu_pkg_avg_w"].where(
        run["power_cpu_pkg_avg_w"].notna(), run["power_calculated_w"]
    )
    # Axe de temps cumulé séparé par phase enc/dec.
    run["elapsed_s"] = 0.0
    offset = 0.0
    for direction in ["enc", "dec"]:
        idx = run[run["direction"] == direction].sort_values("frame_ordinal").index
        durations = run.loc[idx, "time_task_s"].fillna(0)
        run.loc[idx, "elapsed_s"] = offset + durations.cumsum().shift(fill_value=0)
        if len(idx):
            offset = float(run.loc[idx, "time_task_s"].fillna(0).sum()) + offset
    run.to_csv(outdir / "puissance_execution_representative.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(12, 6))
    for direction, label in [("enc", "Encodage"), ("dec", "Décodage")]:
        sub = run[run["direction"] == direction]
        if not sub.empty:
            plt.plot(sub["elapsed_s"], sub["power_used_w"], marker="o", linewidth=1.4, label=label)
    plt.xlabel("Temps cumulé depuis le début de l'exécution (s)")
    plt.ylabel("Puissance moyenne CPU package par image (W)")
    plt.title(
        f"Puissance au cours d'une exécution représentative - {rep['curve_id']} "
        f"(répétition {chosen_repeat})"
    )
    plt.grid(True, alpha=.25)
    plt.legend()
    savefig(outdir / "07_puissance_execution_representative.png")
    print(f"[INFO] Puissance representative : {rep['curve_id']}, repetition {chosen_repeat}.")


def plot_precision_and_target(df, outdir, target):
    if "precision" not in df.columns or df["precision"].notna().sum() == 0:
        print("[INFO] Precision non tracee : lancer d'abord l'evaluation YOLO qui produit detection_metrics_by_config.csv.")
        return
    plt.figure(figsize=(11, 7))
    for gop, part in df.groupby("gop", dropna=False):
        plt.scatter(part["bitrate_file_bps"] / 1e6, part["precision"], label=f"GOP {gop}", color=COLOR_YOLO, s=55)
        for _, r in part.iterrows():
            if np.isfinite(r["precision"]) and np.isfinite(r["bitrate_file_bps"]):
                plt.annotate(r["curve_id"], (r["bitrate_file_bps"] / 1e6, r["precision"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.axhline(target, color="black", linestyle="--", label=f"Cible précision = {target:.2f}")
    plt.xlabel("Débit fichier (Mbit/s)")
    plt.ylabel("Précision YOLO")
    plt.title("Précision de détection vs débit")
    plt.grid(True, alpha=.25)
    plt.legend()
    savefig(outdir / "08_precision_vs_debit.png")

    plt.figure(figsize=(11, 7))
    plt.scatter(df["vcm_energy_j_per_frame"], df["precision"], color=COLOR_YOLO, s=55)
    for _, r in df.iterrows():
        if np.isfinite(r["precision"]) and np.isfinite(r["vcm_energy_j_per_frame"]):
            plt.annotate(r["curve_id"], (r["vcm_energy_j_per_frame"], r["precision"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.axhline(target, color="black", linestyle="--", label=f"Cible précision = {target:.2f}")
    plt.xlabel("Énergie CPU package VCM (J/image source)")
    plt.ylabel("Précision YOLO")
    plt.title("Précision de détection vs énergie par image")
    plt.grid(True, alpha=.25)
    plt.legend()
    savefig(outdir / "09_precision_vs_energie_par_image.png")

    selected = df[df["precision"] >= target].copy()
    selected = selected.sort_values(["vcm_energy_j_per_frame", "bitrate_file_bps"])
    cols = [c for c in ["curve_id", "campaign", "sequence", "gop", "resolution", "checkpoint",
                         "precision", "recall", "f1", "map50", "map50_95",
                         "bitrate_file_bps", "vcm_energy_j_per_frame", "vcm_time_s_per_frame"] if c in selected.columns]
    selected[cols].to_csv(outdir / "10_configurations_atteignant_precision_cible.csv",
                          index=False, encoding="utf-8-sig")
    print(f"[INFO] Configurations atteignant la precision {target:.2f} : {len(selected)}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-precision", type=float, default=TARGET_PRECISION_DEFAULT)
    ap.add_argument("--output", type=str, default="")
    ap.add_argument("--detection-metrics", type=str, default=str(RESULTS / "detection_metrics_by_config.csv"))
    args = ap.parse_args()

    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.output) if args.output else RESULTS / f"FIGURES_CAHIER_CHARGES_{stamp}"
    outdir.mkdir(parents=True, exist_ok=False)

    df = build_inventory()
    df = add_yolo_metrics(df, Path(args.detection_metrics))
    df.to_csv(outdir / "tableau_global_57_configurations.csv", index=False, encoding="utf-8-sig")
    df[["curve_id", "campaign", "folder_name", "sequence", "gop", "resolution", "checkpoint"]].to_csv(
        outdir / "correspondance_identifiants_configurations.csv", index=False, encoding="utf-8-sig"
    )

    plot_codec_curves(df, outdir)
    representative = plot_decomposition(df, outdir)
    plot_power_trace(representative, outdir)
    plot_precision_and_target(df, outdir, args.target_precision)

    summary = {
        "n_configurations": int(len(df)),
        "campaign_counts": {str(k): int(v) for k, v in df["campaign"].value_counts().items()},
        "n_with_precision": int(df["precision"].notna().sum()) if "precision" in df.columns else 0,
        "target_precision": args.target_precision,
        "energy_scope": "CPU package RAPL gross; firmware counter; not external wattmeter; not whole machine; pending_characterisation",
        "power_definition": "per-frame average power; power_cpu_pkg_avg_w or energy_cpu_pkg_gross_j / time_task_s; not instantaneous sampling",
        "representative_config": str(representative["curve_id"]) if representative is not None else None,
    }
    (outdir / "README_analyse.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n===== TERMINE =====")
    print(f"Dossier : {outdir}")
    print(f"Configurations complètes : {len(df)}")
    print("Les figures de précision et le tableau cible seront ajoutés dès que detection_metrics_by_config.csv sera présent.")


if __name__ == "__main__":
    main()
