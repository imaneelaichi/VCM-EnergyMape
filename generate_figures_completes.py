from pathlib import Path
from datetime import datetime
import re
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path("results/VCM_EnergyMap")

CAMPAIGNS = [
    ROOT / "exp3_v52_8f_r8_base134",
    ROOT / "exp3_visdrone_GLOBAL_36_r8",
    ROOT / "exp3_visdrone_GOP2_4_8_512x288_r8",
]

OUT = ROOT / ("FIGURES_COMPLETES_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
OUT.mkdir(parents=True, exist_ok=False)

COLORS = {
    "S2": "royalblue",
    "S3": "darkorange",
    "S4": "seagreen",
    "V5": "purple",
    "autre": "gray",
}

METRICS = [
    "seq_bitrate_file_bps",
    "seq_bpp_file_mean",
    "psnr_dec_png8_db_mean",
    "enc_time_sum_s",
    "dec_time_sum_s",
    "enc_energy_cpu_pkg_gross_sum_j",
    "dec_energy_cpu_pkg_gross_sum_j",
]

# ============================================================
# 2. EXTRACTION ET AGRÉGATION DES REPETITIONS
# ============================================================

rows = []

for campaign in CAMPAIGNS:
    if not campaign.exists():
        print("Campagne absente :", campaign)
        continue

    count = 0

    for file in campaign.rglob("repeat_summary.csv"):
        try:
            df = pd.read_csv(file)

            if df.empty or "valid" not in df.columns:
                continue

            valid = df["valid"].astype(str).str.lower().isin(
                ["true", "1", "yes"]
            )
            df = df.loc[valid].copy()

            if df.empty:
                continue

            name = file.parent.name

            gop = re.search(r"gop(\d+)", name, re.I)
            res = re.search(r"(\d{3,4}x\d{3,4})", name)
            base = re.search(r"base[_-]?(\d+)", name, re.I)
            seq = re.search(r"(S[234])", name, re.I)

            if seq:
                sequence = seq.group(1).upper()
            elif "videos_5" in name.lower():
                sequence = "V5"
            else:
                sequence = "autre"

            row = {
                "campaign": campaign.name,
                "config": name,
                "sequence": sequence,
                "GOP": int(gop.group(1)) if gop else None,
                "resolution": res.group(1) if res else "inconnue",
                "checkpoint": (
                    "base_" + base.group(1) if base else "inconnu"
                ),
                "n_repetitions": len(df),
            }

            for col in METRICS:
                if col in df.columns:
                    values = pd.to_numeric(
                        df[col], errors="coerce"
                    ).dropna()

                    row[col] = (
                        values.mean() if len(values) else float("nan")
                    )
                    row[col + "_std"] = (
                        values.std(ddof=1) if len(values) > 1 else 0.0
                    )

            rows.append(row)
            count += 1

        except Exception as e:
            print("Erreur :", file, e)

    print(campaign.name, ":", count, "configurations valides")

if not rows:
    raise SystemExit("Aucune configuration valide trouvée.")

data = pd.DataFrame(rows)

# Exclure les lignes sans séquence identifiée des figures comparatives
data.to_csv(OUT / "tableau_fusionne_toutes_sequences.csv", index=False)

print("\nTotal configurations :", len(data))
print("Séquences détectées :", sorted(data["sequence"].unique()))

# ============================================================
# 3. FIGURE GLOBALE : DEBIT - PSNR
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7))

for sequence, group in data.groupby("sequence"):
    x = pd.to_numeric(
        group["seq_bitrate_file_bps"], errors="coerce"
    ) / 1e6
    y = pd.to_numeric(
        group["psnr_dec_png8_db_mean"], errors="coerce"
    )

    mask = x.notna() & y.notna()

    ax.scatter(
        x[mask], y[mask],
        label=sequence,
        color=COLORS.get(sequence, "gray"),
        s=55,
        alpha=0.8
    )

ax.set_xlabel("Débit fichier (Mbit/s) — hypothèse 30 FPS")
ax.set_ylabel("PSNR de reconstruction (dB)")
ax.set_title("Comparaison globale : débit – qualité")
ax.grid(True, alpha=0.25)
ax.legend(title="Séquence")
fig.tight_layout()
fig.savefig(OUT / "01_GLOBAL_debit_PSNR.png", dpi=300)
plt.close(fig)

# ============================================================
# 4. FIGURES GLOBALES : TEMPS ET ENERGIE
# ============================================================

GLOBAL_PLOTS = [
    ("enc_time_sum_s", "Temps d'encodage (s)", "02_GLOBAL_encodage.png"),
    ("dec_time_sum_s", "Temps de décodage (s)", "03_GLOBAL_decodage.png"),
    (
        "enc_energy_cpu_pkg_gross_sum_j",
        "Énergie CPU Package encodage (J)",
        "04_GLOBAL_energie_encodage.png"
    ),
    (
        "dec_energy_cpu_pkg_gross_sum_j",
        "Énergie CPU Package décodage (J)",
        "05_GLOBAL_energie_decodage.png"
    ),
]

for col, ylabel, filename in GLOBAL_PLOTS:
    if col not in data.columns:
        continue

    fig, ax = plt.subplots(figsize=(13, 6))

    for sequence, group in data.groupby("sequence"):
        group = group.sort_values(
            ["GOP", "resolution", "checkpoint"],
            na_position="last"
        )
        values = pd.to_numeric(group[col], errors="coerce")
        mask = values.notna()

        ax.scatter(
            range(len(group))[0:len(group)][0:len(group)],
            values,
            color=COLORS.get(sequence, "gray"),
            label=sequence,
            s=35,
            alpha=0.8
        )

    ax.set_ylabel(ylabel)
    ax.set_xlabel("Configurations regroupées par séquence")
    ax.set_title(ylabel + " — toutes les séquences")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(title="Séquence")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)

# ============================================================
# 5. FIGURES SEPAREES POUR S2, S3, S4 ET V5
# ============================================================

for sequence, group in data.groupby("sequence"):

    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", sequence)
    group = group.sort_values(
        ["GOP", "resolution", "checkpoint"],
        na_position="last"
    )

    # Débit - PSNR
    fig, ax = plt.subplots(figsize=(9, 6))

    for campaign, part in group.groupby("campaign"):
        x = pd.to_numeric(
            part["seq_bitrate_file_bps"], errors="coerce"
        ) / 1e6
        y = pd.to_numeric(
            part["psnr_dec_png8_db_mean"], errors="coerce"
        )
        mask = x.notna() & y.notna()

        ax.scatter(
            x[mask], y[mask],
            label=campaign,
            s=55,
            alpha=0.8
        )

    ax.set_xlabel("Débit fichier (Mbit/s) — hypothèse 30 FPS")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"Séquence {sequence} : débit – qualité")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"{safe}_01_debit_PSNR.png", dpi=300)
    plt.close(fig)

    # Temps et énergie
    SEQUENCE_PLOTS = [
        ("enc_time_sum_s", "Temps encodage (s)", "02_encodage"),
        ("dec_time_sum_s", "Temps décodage (s)", "03_decodage"),
        (
            "enc_energy_cpu_pkg_gross_sum_j",
            "Énergie CPU Package encodage (J)",
            "04_energie_encodage"
        ),
        (
            "dec_energy_cpu_pkg_gross_sum_j",
            "Énergie CPU Package décodage (J)",
            "05_energie_decodage"
        ),
    ]

    for col, ylabel, suffix in SEQUENCE_PLOTS:
        if col not in group.columns:
            continue

        values = pd.to_numeric(group[col], errors="coerce")
        mask = values.notna()

        if not mask.any():
            continue

        labels = [
            f"G{int(g) if pd.notna(g) else '?'}-{r}-{b}"
            for g, r, b in zip(
                group.loc[mask, "GOP"],
                group.loc[mask, "resolution"],
                group.loc[mask, "checkpoint"]
            )
        ]

        fig, ax = plt.subplots(
            figsize=(max(10, len(labels) * 0.35), 6)
        )

        ax.bar(
            range(len(labels)),
            values[mask],
            color=COLORS.get(sequence, "royalblue")
        )

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=65, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{sequence} : {ylabel}")
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / f"{safe}_{suffix}.png", dpi=300)
        plt.close(fig)

# ============================================================
# 6. COMPARAISON DU PSNR MOYEN PAR GOP ET SEQUENCE
# ============================================================

gop_data = data.dropna(subset=["GOP"]).copy()
gop_data["GOP"] = pd.to_numeric(gop_data["GOP"], errors="coerce")

gop_means = (
    gop_data.groupby(["sequence", "GOP"])["psnr_dec_png8_db_mean"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(9, 6))

for sequence, group in gop_means.groupby("sequence"):
    group = group.sort_values("GOP")
    ax.plot(
        group["GOP"],
        group["psnr_dec_png8_db_mean"],
        marker="o",
        label=sequence,
        color=COLORS.get(sequence, "gray")
    )

ax.set_xlabel("GOP")
ax.set_ylabel("PSNR moyen (dB)")
ax.set_title("PSNR moyen selon le GOP et la séquence")
ax.grid(True, alpha=0.25)
ax.legend(title="Séquence")
fig.tight_layout()
fig.savefig(OUT / "06_GLOBAL_PSNR_par_GOP_sequence.png", dpi=300)
plt.close(fig)

# ============================================================
# 7. RAPPORT FINAL
# ============================================================

print("\n==============================================")
print("GENERATION DES FIGURES TERMINEE")
print("Configurations agrégées :", len(data))
print("Séquences :", ", ".join(sorted(data["sequence"].unique())))
print("Dossier de sortie :", OUT.resolve())
print("CSV fusionné :", (OUT / "tableau_fusionne_toutes_sequences.csv").resolve())
print("Les résultats originaux sont conservés.")
print("Énergie : CPU Package brut, caractérisation en attente.")
print("Débit : calculé avec hypothèse 30 FPS.")
print("==============================================")
