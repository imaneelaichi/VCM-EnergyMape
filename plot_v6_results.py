#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Graphiques des pilotes V6.1 (lecture seule).
- Lit les CSV encoder_components.csv et decoder_components.csv.
- Ne modifie jamais les résultats sources.
- Produit des PNG et un résumé CSV dans un dossier de sortie séparé.

Important : les énergies affichées sont des deltas bruts RAPL CPU Package.
Elles ne sont ni spécifiques au processus ni des énergies nettes (aucune
baseline idle validée n'est appliquée). Les sous-opérations d'entropie qui
n'ont pas d'énergie propre ne sont pas artificiellement ventilées.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_RUNS = [
    "results/v6_real_pilot",
    "results/v6_real_pilot_check",
    "results/v6_real_pilot_stable",
]

ENERGY_ALIASES = [
    "energy_cpu_package_gross_j",
    "cpu_package_gross_energy_j",
    "package_gross_energy_j",
    "energy_package_gross_j",
    "gross_energy_j",
    "energy_gross_j",
    "energy_cpu_package_j",
    "cpu_package_energy_j",
    "package_energy_j",
    "energy_j",
]
DURATION_ALIASES = [
    "duration_s", "duration_sec", "duration_seconds",
    "elapsed_s", "time_s", "duration",
]
ROW_KIND_ALIASES = ["row_kind", "kind", "record_type"]
NAME_ALIASES = ["component", "pipeline_stage", "stage", "segment_name", "name"]
FRAME_TOTAL_KINDS = {"frame_total", "total", "frame"}
GAP_KINDS = {"unassigned_gap_total", "unassigned_gaps", "gaps", "gap_total"}
ADDITIVE_KINDS = {"stage", "block", "component", "unassigned_gap_total",
                  "unassigned_gaps", "gaps", "gap_total"}


def norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_col(df: pd.DataFrame, aliases: list[str]) -> str | None:
    mapping = {norm(c): c for c in df.columns}
    for alias in aliases:
        if norm(alias) in mapping:
            return mapping[norm(alias)]
    return None


def numeric_column(df: pd.DataFrame, aliases: list[str]) -> tuple[str | None, float]:
    """Return column and multiplier to convert its values to Joules/seconds."""
    col = find_col(df, aliases)
    if col:
        return col, 1.0

    # Accepte les unités explicitement présentes dans le nom.
    for c in df.columns:
        n = norm(c)
        if "pwh" in n and ("energy" in n or "package" in n):
            return c, 3.6e-9  # pico-watt-hour -> joule
        if "mwh" in n and "energy" in n:
            return c, 3.6
    return None, 1.0


def read_csv(path: Path) -> pd.DataFrame:
    # utf-8-sig gère également les CSV exportés depuis Windows/Excel.
    return pd.read_csv(path, encoding="utf-8-sig")


def get_energy_and_time(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, str, str]:
    ecol, emult = numeric_column(df, ENERGY_ALIASES)
    tcol, tmult = numeric_column(df, DURATION_ALIASES)
    if ecol is None:
        raise ValueError(
            f"Colonne énergie introuvable. Colonnes disponibles : {list(df.columns)}"
        )
    if tcol is None:
        raise ValueError(
            f"Colonne durée introuvable. Colonnes disponibles : {list(df.columns)}"
        )
    energy = pd.to_numeric(df[ecol], errors="coerce") * emult
    duration = pd.to_numeric(df[tcol], errors="coerce") * tmult
    return energy, duration, ecol, tcol


def select_additive_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Sélectionne les lignes additives stage/block/gaps.
    Les lignes group/frame_total sont exclues pour éviter le double comptage.
    """
    kind_col = find_col(df, ROW_KIND_ALIASES)
    if kind_col:
        kinds = df[kind_col].map(norm)
        mask = kinds.isin(ADDITIVE_KINDS)
        # Tolère quelques variantes explicites.
        mask |= kinds.str.contains("unassigned_gap", na=False)
        selected = df.loc[mask].copy()
        if not selected.empty:
            return selected, kinds.loc[mask]

    # Repli prudent : exclure les agrégats connus si row_kind absent.
    selected = df.copy()
    for c in selected.columns:
        if norm(c) in {"branch", "phase"}:
            continue
    name_col = find_col(selected, NAME_ALIASES)
    if name_col:
        labels = selected[name_col].astype(str).str.lower()
        selected = selected[
            ~labels.str.contains(r"frame.?total|^group$|aggregate|summary", regex=True)
        ].copy()
    return selected, pd.Series(["component"] * len(selected), index=selected.index)


def label_for_row(row: pd.Series, name_col: str | None, kind_col: str | None) -> str:
    if name_col:
        value = row.get(name_col)
        if pd.notna(value) and str(value).strip() not in {"", "-", "nan"}:
            return str(value).strip()
    if kind_col:
        value = row.get(kind_col)
        if pd.notna(value):
            return str(value)
    return "composant_non_nomme"


def load_one(run_dir: Path, phase: str) -> dict:
    csv_path = run_dir / f"{phase}_components.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV absent : {csv_path}")
    df = read_csv(csv_path)
    energy, duration, ecol, tcol = get_energy_and_time(df)

    kind_col = find_col(df, ROW_KIND_ALIASES)
    name_col = find_col(df, NAME_ALIASES)

    # Totaux : priorité à la ligne frame_total. Sinon, utiliser le total
    # reporté dans les colonnes de partition si présent; sinon somme additive.
    total_mask = pd.Series(False, index=df.index)
    if kind_col:
        total_mask = df[kind_col].map(norm).isin(FRAME_TOTAL_KINDS)
    if total_mask.any():
        total_energy = energy.loc[total_mask].dropna().iloc[-1] if energy.loc[total_mask].notna().any() else math.nan
        total_duration = duration.loc[total_mask].dropna().iloc[-1] if duration.loc[total_mask].notna().any() else math.nan
    else:
        additive, _ = select_additive_rows(df)
        total_energy = energy.loc[additive.index].sum(min_count=1)
        total_duration = duration.loc[additive.index].sum(min_count=1)

    additive, _ = select_additive_rows(df)
    additive_energy = energy.loc[additive.index]
    additive_duration = duration.loc[additive.index]
    labels = [
        label_for_row(row, name_col, kind_col)
        for _, row in additive.iterrows()
    ]

    comp = pd.DataFrame({
        "component": labels,
        "energy_gross_j": additive_energy.to_numpy(),
        "duration_s": additive_duration.to_numpy(),
    })
    comp = comp.groupby("component", as_index=False).sum(numeric_only=True)
    comp = comp.sort_values("energy_gross_j", ascending=False, na_position="last")

    return {
        "run": run_dir.name,
        "phase": phase,
        "total_energy_j": float(total_energy) if pd.notna(total_energy) else math.nan,
        "total_duration_s": float(total_duration) if pd.notna(total_duration) else math.nan,
        "mean_package_power_w": (
            float(total_energy / total_duration)
            if pd.notna(total_energy) and pd.notna(total_duration) and total_duration > 0
            else math.nan
        ),
        "components": comp,
        "energy_column": ecol,
        "duration_column": tcol,
        "source_csv": str(csv_path),
    }


def plot_component_bars(results: list[dict], phase: str, metric: str, ylabel: str,
                        title: str, output: Path) -> None:
    selected = [r for r in results if r["phase"] == phase]
    if not selected:
        return
    all_names = sorted({
        name for r in selected for name in r["components"]["component"].tolist()
    })
    if not all_names:
        return
    fig, ax = plt.subplots(figsize=(max(10, len(all_names) * 0.75), 6))
    x = list(range(len(all_names)))
    width = 0.8 / max(1, len(selected))
    for i, r in enumerate(selected):
        values = r["components"].set_index("component")[metric].to_dict()
        offsets = [v + (i - (len(selected) - 1) / 2) * width for v in x]
        heights = [values.get(name, 0.0) for name in all_names]
        ax.bar(offsets, heights, width=width, label=r["run"])
    ax.set_xticks(x)
    ax.set_xticklabels(all_names, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_totals(results: list[dict], output_dir: Path) -> None:
    for metric, ylabel, filename, title in [
        ("total_energy_j", "Énergie brute CPU Package (J)", "totaux_energie.png",
         "Énergie brute CPU Package par exécution et phase"),
        ("total_duration_s", "Durée (s)", "totaux_duree.png",
         "Durée par exécution et phase"),
        ("mean_package_power_w", "Puissance moyenne CPU Package (W)", "puissance_moyenne.png",
         "Puissance moyenne calculée : énergie / durée"),
    ]:
        pivot = pd.DataFrame(results).pivot(index="run", columns="phase", values=metric)
        ax = pivot.plot(kind="bar", figsize=(10, 5))
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=20)
        ax.figure.tight_layout()
        ax.figure.savefig(output_dir / filename, dpi=180)
        plt.close(ax.figure)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Génère des graphiques à partir des trois pilotes V6.1, sans modifier les CSV."
    )
    parser.add_argument("--root", default=".", help="Racine du projet")
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS,
                        help="Dossiers des exécutions (chemins relatifs à --root)")
    parser.add_argument("--out", default="results/v6_pilot_plots",
                        help="Dossier de sortie des graphiques")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = (root / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    errors = []
    for run_rel in args.runs:
        run_dir = (root / run_rel).resolve()
        if not run_dir.is_dir():
            errors.append(f"Dossier absent : {run_dir}")
            continue
        for phase in ("encoder", "decoder"):
            try:
                results.append(load_one(run_dir, phase))
            except Exception as exc:
                errors.append(f"{run_dir.name}/{phase} : {exc}")

    if not results:
        print("Aucun résultat exploitable.")
        for err in errors:
            print("ERREUR:", err)
        return 2

    summary = pd.DataFrame([{
        "run": r["run"],
        "phase": r["phase"],
        "energy_cpu_package_gross_j": r["total_energy_j"],
        "duration_s": r["total_duration_s"],
        "mean_cpu_package_power_w": r["mean_package_power_w"],
        "energy_source_column": r["energy_column"],
        "duration_source_column": r["duration_column"],
        "source_csv": r["source_csv"],
        "energy_scope": "RAPL CPU Package brut; non spécifique au processus",
        "net_energy_available": False,
        "reportable": False,
    } for r in results])
    summary.to_csv(out_dir / "resume_pilotes.csv", index=False, encoding="utf-8-sig")

    for phase, phase_label in [("encoder", "Encodeur"), ("decoder", "Décodeur")]:
        plot_component_bars(
            results, phase, "energy_gross_j", "Énergie brute CPU Package (J)",
            f"{phase_label} — énergie brute par composant",
            out_dir / f"{phase}_energie_composants.png",
        )
        plot_component_bars(
            results, phase, "duration_s", "Durée (s)",
            f"{phase_label} — durée par composant",
            out_dir / f"{phase}_duree_composants.png",
        )
    plot_totals(results, out_dir)

    print(f"Graphiques et résumé enregistrés dans : {out_dir}")
    print(f"Nombre de phases chargées : {len(results)}")
    print("\nRésumé :")
    print(summary[["run", "phase", "energy_cpu_package_gross_j",
                   "duration_s", "mean_cpu_package_power_w"]].to_string(index=False))
    if errors:
        print("\nAvertissements / fichiers non chargés :")
        for err in errors:
            print("-", err)
    print("\nAttention : valeurs brutes exploratoires, non spécifiques au processus.")
    print("Aucune énergie nette n'est calculée : baseline idle non validée.")
    print("Ne pas additionner les lignes agrégées group/frame_total aux composants.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
