import csv
import math
import statistics
from pathlib import Path
from collections import defaultdict

source = Path(
    r"results\VCM_EnergyMap\exp3_v52_8f_r8_base134"
    r"\_master_codec_yolo_FIXED_20261201_142933"
    r"\master_codec_yolo_96_repetitions_FIXED.csv"
)

out = Path(r"results\VCM_EnergyMap\exp3_v52_8f_r8_base134\_ANALYSIS_S1")
out.mkdir(parents=True, exist_ok=True)

if not source.exists():
    raise FileNotFoundError(source)

with source.open("r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 96:
    raise ValueError(f"96 lignes attendues, {len(rows)} trouvees")

groups = defaultdict(list)

for r in rows:
    groups[r["config_id"]].append(r)

if len(groups) != 12:
    raise ValueError(f"12 configurations attendues, {len(groups)} trouvees")

for config, data in groups.items():
    if len(data) != 8:
        raise ValueError(f"{config}: 8 repetitions attendues, {len(data)} trouvees")
    if len({r["repeat"] for r in data}) != 8:
        raise ValueError(f"{config}: repetitions dupliquees ou manquantes")
    if any(r["codec_valid"].lower() != "true" for r in data):
        raise ValueError(f"{config}: repetition codec invalide")

def number(row, key):
    value = row[key].strip()
    if not value:
        raise ValueError(f"Valeur vide: {key}")
    return float(value)

# Mesures derivees par repetition : 8 images par repetition
per_repeat = []

for r in rows:
    n = 8
    enc_e = number(r, "enc_energy_gross_j")
    dec_e = number(r, "dec_energy_gross_j")
    enc_t = number(r, "enc_time_s")
    dec_t = number(r, "dec_time_s")

    item = dict(r)
    item["enc_energy_j_per_image"] = enc_e / n
    item["dec_energy_j_per_image"] = dec_e / n
    item["codec_energy_j_per_image"] = (enc_e + dec_e) / n
    item["enc_time_s_per_image"] = enc_t / n
    item["dec_time_s_per_image"] = dec_t / n
    item["codec_time_s_per_image"] = (enc_t + dec_t) / n
    per_repeat.append(item)

per_repeat_path = out / "codec_per_repeat_per_image.csv"

with per_repeat_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(per_repeat[0].keys()))
    writer.writeheader()
    writer.writerows(per_repeat)

# Statistiques descriptives sur les 8 repetitions de chaque configuration
metrics = [
    "enc_energy_j_per_image",
    "dec_energy_j_per_image",
    "codec_energy_j_per_image",
    "enc_time_s_per_image",
    "dec_time_s_per_image",
    "codec_time_s_per_image",
    "bitrate_payload_bps",
    "bpp_payload",
    "psnr_db",
]

summary = []

for config in sorted(groups):
    data = [x for x in per_repeat if x["config_id"] == config]
    first = data[0]

    result = {
        "config_id": config,
        "checkpoint": first["checkpoint"],
        "gop": first["gop"],
        "resolution": first["resolution"],
        "n_repeats": len(data),
        "n_images_per_repeat": 8,
    }

    for metric in metrics:
        values = [float(x[metric]) for x in data]
        mean = statistics.mean(values)
        sd = statistics.stdev(values)
        cv = (sd / mean * 100) if mean != 0 else math.nan

        result[metric + "_mean"] = mean
        result[metric + "_sd"] = sd
        result[metric + "_cv_percent"] = cv

    summary.append(result)

summary_path = out / "codec_summary_12_configurations.csv"

with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    writer.writeheader()
    writer.writerows(summary)

print("========== CALCUL TERMINE ==========")
print("Lignes source :", len(rows))
print("Configurations :", len(groups))
print("Repetitions par configuration : 8")
print("Images par repetition : 8")
print("Lignes derivees :", len(per_repeat))
print("Tableau par repetition :", per_repeat_path)
print("Resume des 12 configurations :", summary_path)

print("\n========== APERCU C1 ==========")
for key in [
    "enc_energy_j_per_image_mean",
    "dec_energy_j_per_image_mean",
    "codec_energy_j_per_image_mean",
    "enc_time_s_per_image_mean",
    "dec_time_s_per_image_mean",
    "codec_time_s_per_image_mean",
]:
    print(key, "=", summary[0][key])

print("\n========== APERCU C8 ==========")
c8 = next(x for x in summary if x["config_id"] == "C8")
for key in [
    "codec_energy_j_per_image_mean",
    "codec_energy_j_per_image_sd",
    "codec_time_s_per_image_mean",
]:
    print(key, "=", c8[key])
