
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VCM-EnergyMap - Pipeline unifie d'analyse V6.1

Fonctions :
1. Lecture des trois pilotes existants.
2. Analyse encodeur et decodeur.
3. Energie CPU Package brute par composant.
4. Temps par composant.
5. Comparaison des pilotes.
6. Export CSV et graphiques PNG.
7. Controle de partition energetique.

IMPORTANT :
- Les lignes group sont exclues des sommes additives.
- Les lignes frame_total servent uniquement aux totaux.
- Les sous-operations entropiques ont un temps, pas une energie individuelle.
- L'energie est brute CPU Package RAPL, non specifique au processus.
- Ce script ne relance aucune mesure.
"""

from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(".")
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR = RESULTS_DIR / "v6_analysis_unified"

PILOTS = {
    "Pilote 1": "v6_real_pilot",
    "Pilote 2": "v6_real_pilot_check",
    "Pilote 3": "v6_real_pilot_stable",
}

ENERGY_COL = "energy_cpu_pkg_gross_j"
TIME_COL = "time_emi_s"

# Lignes additives : ne pas ajouter les groupes agreges.
ADDITIVE_KINDS = [
    "stage",
    "block",
    "unassigned_gap_total",
]


# ============================================================
# 2. LECTURE DES CSV
# ============================================================

def load_csv(pilot_folder, direction):

    filename = f"{direction}_components.csv"

    path = RESULTS_DIR / pilot_folder / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    df = pd.read_csv(path)

    required = [
        "row_kind",
        "component",
        ENERGY_COL,
        TIME_COL,
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes absentes dans {path}: {missing}"
        )

    return df


def load_all_results():

    all_data = []

    for pilot_label, folder in PILOTS.items():

        for direction in ["encoder", "decoder"]:

            print(
                f"Lecture : {pilot_label} / {direction}"
            )

            df = load_csv(folder, direction)

            df["pilot_label"] = pilot_label
            df["pilot_folder"] = folder
            df["direction"] = direction

            all_data.append(df)

    return pd.concat(
        all_data,
        ignore_index=True
    )


# ============================================================
# 3. SEPARATION DES TYPES DE LIGNES
# ============================================================

def prepare_data(df):

    additive = df[
        df["row_kind"].isin(ADDITIVE_KINDS)
    ].copy()

    frame_totals = df[
        df["row_kind"] == "frame_total"
    ].copy()

    groups = df[
        df["row_kind"] == "group"
    ].copy()

    subops = df[
        df["row_kind"] == "subop_time_only"
    ].copy()

    return additive, frame_totals, groups, subops


# ============================================================
# 4. ANALYSE PAR COMPOSANT
# ============================================================

def calculate_components(additive):

    result = (
        additive.groupby(
            [
                "pilot_label",
                "pilot_folder",
                "direction",
                "row_kind",
                "component",
            ],
            as_index=False,
            dropna=False,
        )
        .agg(
            energy_cpu_pkg_gross_j=(
                ENERGY_COL,
                lambda x: x.sum(min_count=1)
            ),
            time_emi_s=(
                TIME_COL,
                lambda x: x.sum(min_count=1)
            ),
        )
    )

    result["energy_scope"] = (
        "CPU Package RAPL brut"
    )

    result["energy_reportable"] = False

    return result


# ============================================================
# 5. TOTAUX ENCODEUR / DECODEUR
# ============================================================


def calculate_totals(
    additive,
    frame_totals
):

    records = []

    for pilot_label, folder in PILOTS.items():

        for direction in ["encoder", "decoder"]:

            # Energie totale : ligne frame_total.
            subset_energy = frame_totals[
                (frame_totals["pilot_label"] == pilot_label)
                & (frame_totals["direction"] == direction)
            ]

            if not subset_energy.empty:

                energy = pd.to_numeric(
                    subset_energy[ENERGY_COL],
                    errors="coerce"
                ).sum(min_count=1)

                energy_source = "frame_total"

            else:

                subset_energy = additive[
                    (additive["pilot_label"] == pilot_label)
                    & (additive["direction"] == direction)
                ]

                energy = pd.to_numeric(
                    subset_energy[ENERGY_COL],
                    errors="coerce"
                ).sum(min_count=1)

                energy_source = "somme additive"

            # Duree globale reelle : ligne frame_total.
            subset_duration = frame_totals[
                (frame_totals["pilot_label"] == pilot_label)
                & (frame_totals["direction"] == direction)
            ]

            duration = pd.to_numeric(
                subset_duration[TIME_COL],
                errors="coerce"
            ).sum(min_count=1)

            power = (
                energy / duration
                if pd.notna(energy)
                and pd.notna(duration)
                and duration > 0
                else None
            )

            records.append({
                "pilot_label": pilot_label,
                "pilot_folder": folder,
                "direction": direction,
                "energy_cpu_pkg_gross_j": energy,
                "duration_s": duration,
                "average_power_w": power,
                "total_source": energy_source,
                "energy_reportable": False,
            })

    return pd.DataFrame(records)


# ============================================================
# 6. CONTROLE DE PARTITION
# ============================================================

def check_partition(
    additive,
    totals
):

    records = []

    for _, total in totals.iterrows():

        subset = additive[
            (additive["pilot_label"] == total["pilot_label"])
            & (additive["direction"] == total["direction"])
        ]

        energy_sum = pd.to_numeric(
            subset[ENERGY_COL],
            errors="coerce"
        ).sum(min_count=1)

        time_sum = pd.to_numeric(
            subset[TIME_COL],
            errors="coerce"
        ).sum(min_count=1)

        records.append({
            "pilot": total["pilot_label"],
            "direction": total["direction"],
            "frame_total_energy_j":
                total["energy_cpu_pkg_gross_j"],
            "sum_components_energy_j": energy_sum,
            "energy_difference_j":
                energy_sum - total["energy_cpu_pkg_gross_j"],
            "frame_total_time_s":
                total["duration_s"],
            "sum_components_time_s": time_sum,
            "time_difference_s":
                time_sum - total["duration_s"],
        })

    return pd.DataFrame(records)


# ============================================================
# 7. GRAPHIQUE ENERGIE PAR COMPOSANT
# ============================================================

def plot_component_energy(components):

    for direction in ["encoder", "decoder"]:

        data = components[
            components["direction"] == direction
        ]

        pivot = data.pivot_table(
            index="component",
            columns="pilot_label",
            values=ENERGY_COL,
            aggfunc="sum"
        )

        if pivot.empty:
            continue

        ax = pivot.plot(
            kind="bar",
            figsize=(13, 6),
            width=0.8
        )

        ax.set_title(
            f"Energie CPU Package brute par composant - {direction}"
        )

        ax.set_xlabel("Composant")
        ax.set_ylabel("Energie (J)")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"energie_composants_{direction}.png",
            dpi=180
        )

        plt.close()


# ============================================================
# 8. GRAPHIQUE TEMPS PAR COMPOSANT
# ============================================================

def plot_component_time(components):

    for direction in ["encoder", "decoder"]:

        data = components[
            components["direction"] == direction
        ]

        pivot = data.pivot_table(
            index="component",
            columns="pilot_label",
            values=TIME_COL,
            aggfunc="sum"
        )

        if pivot.empty:
            continue

        ax = pivot.plot(
            kind="bar",
            figsize=(13, 6),
            width=0.8
        )

        ax.set_title(
            f"Temps par composant - {direction}"
        )

        ax.set_xlabel("Composant")
        ax.set_ylabel("Temps (secondes)")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"temps_composants_{direction}.png",
            dpi=180
        )

        plt.close()


# ============================================================
# 9. COMPARAISON DES TOTAUX
# ============================================================

def plot_totals(totals):

    for column, title, ylabel, filename in [
        (
            "energy_cpu_pkg_gross_j",
            "Energie CPU Package brute totale",
            "Energie (J)",
            "energie_totale_pilotes.png",
        ),
        (
            "duration_s",
            "Temps total encodeur / decodeur",
            "Temps (secondes)",
            "duree_totale_pilotes.png",
        ),
        (
            "average_power_w",
            "Puissance moyenne CPU Package",
            "Puissance (W)",
            "puissance_moyenne_pilotes.png",
        ),
    ]:

        pivot = totals.pivot(
            index="pilot_label",
            columns="direction",
            values=column
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(9, 5),
            width=0.7
        )

        ax.set_title(title)
        ax.set_xlabel("Execution")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=180
        )

        plt.close()


# ============================================================
# 10. TEMPS DES SOUS-OPERATIONS ENTROPIQUES
# ============================================================

def export_entropy_subops(subops):

    if subops.empty:
        print("Aucune sous-operation entropique trouvee.")
        return

    columns = [
        "pilot_label",
        "direction",
        "component",
        TIME_COL,
    ]

    subops[columns].to_csv(
        OUTPUT_DIR / "temps_sous_operations_entropiques.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 11. RAPPORT METHODOLOGIQUE
# ============================================================

def write_report():

    report = """
VCM-EnergyMap - Analyse des pilotes V6.1

1. Energie
L'energie affichee est l'energie brute CPU Package RAPL en joules.
Elle est mesuree au niveau du package CPU et n'est pas specifique
au processus Python.

2. Energie nette
Aucun baseline idle valide n'est applique ici.
Les valeurs ne doivent donc pas etre interpretees comme energie nette.

3. Resolution
La validation de la resolution et de l'incertitude du compteur
n'est pas terminee. Les resultats restent exploratoires.

4. Double comptage
Les lignes group sont exclues des sommes additives car elles
representent des agregats de stages/blocs.
Les lignes frame_total sont utilisees uniquement pour les totaux.

5. Codage entropique
Les sous-operations du bloc y_entropy_block ont des temps individuels.
Leur energie n'est pas mesuree individuellement.
L'energie reste attribuee au bloc y_entropy_block.

6. Perimetre
Ce programme analyse les trois pilotes existants.
Il ne relance pas le codec, le pretraitement ou l'inference.
"""

    with open(
        OUTPUT_DIR / "rapport_methodologique.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(report)


# ============================================================
# 12. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("\n====================================")
    print(" VCM-EnergyMap - Analyse unifiee")
    print("====================================\n")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        raw = load_all_results()

        additive, frame_totals, groups, subops = (
            prepare_data(raw)
        )

        components = calculate_components(
            additive
        )

        totals = calculate_totals(
            additive,
            frame_totals
        )

        checks = check_partition(
            additive,
            totals
        )

        # Export des tableaux.
        components.to_csv(
            OUTPUT_DIR / "composants_additifs.csv",
            index=False,
            encoding="utf-8-sig"
        )

        totals.to_csv(
            OUTPUT_DIR / "totaux_encodeur_decodeur.csv",
            index=False,
            encoding="utf-8-sig"
        )

        checks.to_csv(
            OUTPUT_DIR / "controle_partition.csv",
            index=False,
            encoding="utf-8-sig"
        )

        export_entropy_subops(subops)

        # Generation des graphiques.
        plot_component_energy(components)
        plot_component_time(components)
        plot_totals(totals)

        write_report()

        print("\n=== TOTAUX ===")

        print(
            totals[
                [
                    "pilot_label",
                    "direction",
                    "energy_cpu_pkg_gross_j",
                    "duration_s",
                    "average_power_w",
                ]
            ].to_string(index=False)
        )

        print("\n=== CONTROLE DE PARTITION ===")

        print(
            checks.to_string(index=False)
        )

        print(
            "\nAnalyse terminee avec succes."
        )

        print(
            f"Resultats : {OUTPUT_DIR.resolve()}"
        )

        print(
            "\nAttention : energie brute CPU Package exploratoire."
        )

    except Exception as error:

        print("\nERREUR :", error)

        return 1

    return 0


if __name__ == "__main__":

    sys.exit(main())
