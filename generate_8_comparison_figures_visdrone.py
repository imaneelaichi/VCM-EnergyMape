
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VCM-EnergyMap — Génération de 8 figures comparatives.

Post-traitement uniquement :
- ne lance aucun encodage ;
- ne lance aucun décodage ;
- ne lance aucune détection ;
- ne mesure aucune énergie ;
- ne modifie aucun résultat brut.

Les figures sont générées uniquement si les données nécessaires
sont présentes dans les CSV/JSON disponibles.
"""

from pathlib import Path
import argparse
import re
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEFAULT_ROOT = Path(
    "results/VCM_EnergyMap/exp3_visdrone_GLOBAL_36_r8"
)

ALIASES = {
    "config": [
        "config", "config_id", "experiment_id", "exp_id", "id"
    ],
    "accuracy": [
        "map50", "map_50", "map50_95",
        "precision", "accuracy", "f1"
    ],
    "bitrate": [
        "bitrate_bps", "bitrate", "bit_rate",
        "bits_per_second", "bps"
    ],
    "energy": [
        "energy_j", "energy_total_j",
        "package_energy_j", "total_energy_j"
    ],
    "energy_frame": [
        "energy_per_frame_j", "j_per_frame",
        "energy_frame_j", "energy_per_image_j"
    ],
    "time": [
        "total_time_s", "elapsed_s",
        "duration_s", "time_s", "total_time"
    ],
    "preprocess_time": [
        "preprocess_time_s", "preprocessing_time_s"
    ],
    "encode_time": [
        "encode_time_s", "encoding_time_s"
    ],
    "decode_time": [
        "decode_time_s", "decoding_time_s"
    ],
    "inference_time": [
        "inference_time_s", "detection_time_s",
        "yolo_time_s"
    ],
    "preprocess_energy": [
        "preprocess_energy_j", "preprocessing_energy_j"
    ],
    "encode_energy": [
        "encode_energy_j", "encoding_energy_j"
    ],
    "decode_energy": [
        "decode_energy_j", "decoding_energy_j"
    ],
    "inference_energy": [
        "inference_energy_j", "detection_energy_j",
        "yolo_energy_j"
    ],
    "power": [
        "power_w", "package_power_w", "cpu_power_w"
    ],
    "elapsed": [
        "elapsed_s", "time_from_start_s",
        "timestamp_s", "seconds"
    ],
    "sequence": [
        "sequence", "sequence_name", "video",
        "video_name", "content"
    ],
    "gop": ["gop", "gop_size"],
    "resolution": ["resolution", "resolution_name"],
    "checkpoint": ["checkpoint", "quality_level"],
}


# ============================================================
# 2. UTILITAIRES
# ============================================================

def normalize_name(name):
    return re.sub(
        r"[^a-z0-9]+", "_",
        str(name).lower()
    ).strip("_")


def find_column(df, key):
    normalized = {
        normalize_name(c): c
        for c in df.columns
    }

    for alias in ALIASES[key]:
        alias = normalize_name(alias)

        if alias in normalized:
            return normalized[alias]

    return None


def load_csv_files(root):
    files = list(root.rglob("*.csv"))

    dataframes = []
    errors = []

    for file in files:
        try:
            df = pd.read_csv(file)

            if not df.empty:
                df["_source_file"] = str(file)
                dataframes.append(df)

        except Exception as exc:
            errors.append(
                f"{file}: {exc}"
            )

    return dataframes, errors


def canonicalize(df):
    result = pd.DataFrame(index=df.index)

    for key in ALIASES:
        column = find_column(df, key)

        if column is not None:
            result[key] = df[column]

    result["_source_file"] = df["_source_file"]

    if "config" not in result:
        result["config"] = (
            result["_source_file"]
            .astype(str)
            .str.extract(
                r"(S[234]_C\d{2})",
                expand=False
            )
        )

    if "sequence" not in result:
        result["sequence"] = (
            result["config"]
            .astype(str)
            .str.extract(
                r"(S[234])",
                expand=False
            )
        )

    numeric_columns = [
        "accuracy", "bitrate", "energy",
        "energy_frame", "time",
        "preprocess_time", "encode_time",
        "decode_time", "inference_time",
        "preprocess_energy", "encode_energy",
        "decode_energy", "inference_energy",
        "power", "elapsed", "gop"
    ]

    for column in numeric_columns:
        if column in result:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce"
            )

    return result


def aggregate_configurations(df):
    if "config" not in df:
        return pd.DataFrame()

    numeric_columns = list(
        df.select_dtypes(include=[np.number]).columns
    )

    summary = (
        df.groupby("config")[numeric_columns]
        .mean()
        .reset_index()
    )

    for column in [
        "sequence", "gop",
        "resolution", "checkpoint"
    ]:
        if column in df:
            metadata = (
                df.groupby("config")[column]
                .first()
                .reset_index()
            )

            summary = summary.merge(
                metadata,
                on="config",
                how="left"
            )

    return summary


def save_scatter(
    df, x, y,
    xlabel, ylabel,
    title, output
):
    if x not in df or y not in df:
        return False

    columns = ["config", x, y]

    if "sequence" in df:
        columns.append("sequence")

    data = df[columns].dropna(
        subset=[x, y]
    )

    if data.empty:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))

    if "sequence" in data:
        for name, group in data.groupby("sequence"):
            ax.scatter(
                group[x],
                group[y],
                s=60,
                label=str(name)
            )

        ax.legend(title="Séquence")

    else:
        ax.scatter(
            data[x],
            data[y],
            s=60
        )

    for _, row in data.iterrows():
        ax.annotate(
            str(row["config"]),
            (row[x], row[y]),
            fontsize=7
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)

    return True


def save_component_plot(
    df, columns, labels,
    ylabel, title, output
):
    available = [
        c for c in columns
        if c in df and df[c].notna().any()
    ]

    if len(available) < 2:
        return False

    data = df[
        ["config"] + available
    ].dropna(
        subset=available,
        how="all"
    )

    if data.empty:
        return False

    fig, ax = plt.subplots(figsize=(13, 6))

    positions = np.arange(len(data))
    bottom = np.zeros(len(data))

    for column in available:
        values = data[column].fillna(0).to_numpy()

        label = labels[columns.index(column)]

        ax.bar(
            positions,
            values,
            bottom=bottom,
            label=label
        )

        bottom += values

    ax.set_xticks(positions)
    ax.set_xticklabels(
        data["config"],
        rotation=75
    )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)

    return True


# ============================================================
# 3. GENERATION DES 8 FIGURES
# ============================================================

def generate_figures(summary, raw, output, target_accuracy):

    report = []

    # --------------------------------------------------------
    # FIGURE 1 : PRÉCISION VS DÉBIT
    # --------------------------------------------------------

    ok = save_scatter(
        summary,
        "bitrate",
        "accuracy",
        "Débit (unité du fichier source)",
        "Précision (métrique source)",
        "Figure 1 — Précision vs débit",
        output / "fig01_precision_vs_debit.png"
    )

    report.append(
        f"Figure 1 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    # --------------------------------------------------------
    # FIGURE 2 : PRÉCISION VS ÉNERGIE PAR IMAGE
    # --------------------------------------------------------

    ok = save_scatter(
        summary,
        "energy_frame",
        "accuracy",
        "Énergie par image (J/image)",
        "Précision (métrique source)",
        "Figure 2 — Précision vs énergie par image",
        output / "fig02_precision_vs_energie.png"
    )

    report.append(
        f"Figure 2 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    # --------------------------------------------------------
    # FIGURE 3 : DÉCOMPOSITION DU TEMPS
    # --------------------------------------------------------

    time_columns = [
        "preprocess_time",
        "encode_time",
        "decode_time",
        "inference_time"
    ]

    ok = save_component_plot(
        summary,
        time_columns,
        [
            "Prétraitement",
            "Encodage",
            "Décodage",
            "Inférence"
        ],
        "Temps (secondes)",
        "Figure 3 — Décomposition du temps",
        output / "fig03_decomposition_temps.png"
    )

    report.append(
        f"Figure 3 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    # --------------------------------------------------------
    # FIGURE 4 : DÉCOMPOSITION DE L'ÉNERGIE
    # --------------------------------------------------------

    energy_columns = [
        "preprocess_energy",
        "encode_energy",
        "decode_energy",
        "inference_energy"
    ]

    ok = save_component_plot(
        summary,
        energy_columns,
        [
            "Prétraitement",
            "Encodage",
            "Décodage",
            "Inférence"
        ],
        "Énergie (J)",
        "Figure 4 — Décomposition énergétique",
        output / "fig04_decomposition_energie.png"
    )

    report.append(
        f"Figure 4 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    if ok:
        report.append(
            "ATTENTION Figure 4 : identifier explicitement "
            "les mesures directes et les estimations/proxys."
        )

    # --------------------------------------------------------
    # FIGURE 5 : PUISSANCE AU COURS DU TEMPS
    # --------------------------------------------------------

    ok = False

    if "power" in raw and "elapsed" in raw:

        data = raw[
            ["elapsed", "power"]
        ].dropna().sort_values("elapsed")

        if len(data) >= 3:

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.plot(
                data["elapsed"],
                data["power"]
            )

            ax.set_xlabel("Temps écoulé (s)")
            ax.set_ylabel("Puissance CPU Package (W)")
            ax.set_title(
                "Figure 5 — Profil de puissance"
            )

            ax.grid(alpha=0.25)

            fig.tight_layout()

            fig.savefig(
                output / "fig05_profil_puissance.png",
                dpi=200
            )

            plt.close(fig)

            ok = True

    report.append(
        f"Figure 5 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    # --------------------------------------------------------
    # FIGURE 6 : ÉNERGIE PAR CONFIGURATION
    # --------------------------------------------------------

    ok = False

    if "energy_frame" in summary:

        data = summary[
            ["config", "energy_frame"]
        ].dropna().sort_values("energy_frame")

        if not data.empty:

            fig, ax = plt.subplots(figsize=(13, 6))

            ax.bar(
                data["config"],
                data["energy_frame"]
            )

            ax.set_ylabel("Énergie (J/image)")
            ax.set_title(
                "Figure 6 — Énergie par configuration"
            )

            ax.tick_params(
                axis="x",
                rotation=75
            )

            ax.grid(axis="y", alpha=0.25)

            fig.tight_layout()

            fig.savefig(
                output / "fig06_energie_configuration.png",
                dpi=200
            )

            plt.close(fig)

            ok = True

    report.append(
        f"Figure 6 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    # --------------------------------------------------------
    # FIGURE 7 : DÉBIT VS ÉNERGIE PAR IMAGE
    # --------------------------------------------------------

    ok = save_scatter(
        summary,
        "bitrate",
        "energy_frame",
        "Débit (unité source)",
        "Énergie (J/image)",
        "Figure 7 — Débit vs énergie par image",
        output / "fig07_debit_vs_energie.png"
    )

    report.append(
        f"Figure 7 : {'OK' if ok else 'DONNÉES MANQUANTES'}"
    )

    # --------------------------------------------------------
    # FIGURE 8 : CONFIGURATIONS À PRÉCISION CIBLE
    # --------------------------------------------------------

    ok = False

    required = {
        "config",
        "accuracy",
        "energy_frame"
    }

    if required.issubset(summary.columns):

        data = summary.dropna(
            subset=["accuracy", "energy_frame"]
        ).copy()

        data = data[
            data["accuracy"] >= target_accuracy
        ]

        data = data.sort_values(
            "energy_frame"
        )

        if not data.empty:

            columns = [
                c for c in [
                    "config",
                    "sequence",
                    "gop",
                    "resolution",
                    "checkpoint",
                    "accuracy",
                    "bitrate",
                    "energy_frame",
                    "time"
                ]
                if c in data.columns
            ]

            data[columns].to_csv(
                output / "fig08_tableau_precision_cible.csv",
                index=False
            )

            fig, ax = plt.subplots(
                figsize=(13, max(3, len(data) * 0.45))
            )

            ax.axis("off")

            table = ax.table(
                cellText=data[columns].round(4).astype(str).values,
                colLabels=columns,
                loc="center",
                cellLoc="center"
            )

            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.4)

            ax.set_title(
                f"Figure 8 — Configurations avec précision "
                f">= {target_accuracy}"
            )

            fig.tight_layout()

            fig.savefig(
                output / "fig08_precision_cible.png",
                dpi=200
            )

            plt.close(fig)

            ok = True

    report.append(
        f"Figure 8 : {'OK' if ok else 'AUCUNE CONFIGURATION ADMISSIBLE OU DONNÉES MANQUANTES'}"
    )

    return report


# ============================================================
# 4. PROGRAMME PRINCIPAL
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default=str(DEFAULT_ROOT)
    )

    parser.add_argument(
        "--out",
        default=None
    )

    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=0.80
    )

    args = parser.parse_args()

    root = Path(args.root).resolve()

    output = (
        Path(args.out).resolve()
        if args.out
        else root / "figures_8"
    )

    if not root.exists():
        raise SystemExit(
            f"Dossier introuvable : {root}"
        )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nVCM-EnergyMap — Génération des figures")
    print("=" * 60)

    print(f"Résultats analysés : {root}")

    frames, errors = load_csv_files(root)

    if not frames:
        raise SystemExit(
            "Aucun CSV exploitable trouvé. "
            "Aucune figure ne peut être produite."
        )

    raw = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    canonical = canonicalize(raw)

    summary = aggregate_configurations(
        canonical
    )

    report = generate_figures(
        summary,
        canonical,
        output,
        args.target_accuracy
    )

    if not summary.empty:

        summary.to_csv(
            output / "summary_by_configuration.csv",
            index=False
        )

    report.append("")
    report.append(f"Nombre de CSV analysés : {len(frames)}")
    report.append(
        "Les figures manquantes signalent des données absentes "
        "ou des colonnes non reconnues."
    )
    report.append(
        "Les mesures globales et les proxys doivent rester "
        "clairement distingués."
    )

    if errors:
        report.append("")
        report.append("Fichiers CSV non lus :")
        report.extend(errors)

    report_path = (
        output / "availability_report.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n".join(report))

    print("\n" + "=" * 60)
    print("POST-TRAITEMENT TERMINÉ")
    print(f"Dossier des figures : {output}")
    print("Aucune expérience ni mesure énergétique lancée.")


if __name__ == "__main__":
    main()
