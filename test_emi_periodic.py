import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from v6_energy_v61 import WindowsEmiBackend, EnergyReader

# ParamÃ¨tres du test
PERIOD_S = 0.050
DURATION_S = 10.0
CHANNEL = "RAPL_Package0_PKG"

# Dossier dÃ©diÃ© : ne jamais Ã©craser un rÃ©sultat existant
OUT = Path("results/emi_polling_validation_20261130")


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Le dossier existe dÃ©jÃ  : {OUT}. Aucun fichier Ã©crasÃ©."
        )

    backend = WindowsEmiBackend(pkg_channel=CHANNEL)

    if backend.is_simulated:
        raise RuntimeError("Backend simulÃ© interdit pour ce test.")

    reader = EnergyReader(backend, pkg_channel=CHANNEL)

    print("Backend :", backend.describe())
    print(f"DurÃ©e cible : {DURATION_S} s")
    print(f"PÃ©riode cible : {PERIOD_S * 1000:.1f} ms")
    print("DÃ©but du test...")

    records = []
    missed_slots = 0

    start = time.perf_counter()
    end = start + DURATION_S
    deadline = start

    while deadline < end:
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

        host_start = time.perf_counter()
        snap = reader.snapshot()
        host_end = time.perf_counter()

        energy_pwh, timestamp_100ns = snap.counters[CHANNEL]

        records.append({
            "snapshot_index": snap.index,
            "scheduled_s": deadline - start,
            "host_start_s": host_start - start,
            "host_end_s": host_end - start,
            "lateness_s": host_start - deadline,
            "read_latency_s": snap.latency_s,
            "energy_pwh": energy_pwh,
            "timestamp_100ns": timestamp_100ns,
        })

        deadline += PERIOD_S

        # Ã‰viter les lectures de rattrapage en rafale
        now = time.perf_counter()
        if deadline < now:
            skipped = int((now - deadline) // PERIOD_S) + 1
            missed_slots += skipped
            deadline += skipped * PERIOD_S

    actual_duration = time.perf_counter() - start

    # CrÃ©ation du dossier uniquement aprÃ¨s le test
    OUT.mkdir(parents=True, exist_ok=False)

    csv_path = OUT / "emi_samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    latencies = [r["read_latency_s"] for r in records]
    intervals = [
        records[i]["host_start_s"] - records[i - 1]["host_start_s"]
        for i in range(1, len(records))
    ]

    metadata = {
        "experiment": "EMI periodic polling validation",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.describe(),
        "channel": CHANNEL,
        "target_period_s": PERIOD_S,
        "target_duration_s": DURATION_S,
        "actual_duration_s": actual_duration,
        "number_of_reads": len(records),
        "missed_slots": missed_slots,
        "python": sys.version,
        "platform": platform.platform(),
        "read_latency_mean_s": sum(latencies) / len(latencies),
        "read_latency_max_s": max(latencies),
        "host_interval_mean_s": (
            sum(intervals) / len(intervals) if intervals else None
        ),
        "warning": (
            "Cadence observÃ©e, pas rÃ©solution matÃ©rielle validÃ©e. "
            "Ã‰nergie CPU Package, pas Ã©nergie isolÃ©e du processus."
        ),
    }

    with (OUT / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n=== TEST TERMINÃ‰ ===")
    print("Lectures :", len(records))
    print("CrÃ©neaux manquÃ©s :", missed_slots)
    print("DurÃ©e rÃ©elle :", round(actual_duration, 3), "s")
    print("Latence moyenne :", round(metadata["read_latency_mean_s"] * 1000, 3), "ms")
    print("Latence maximale :", round(metadata["read_latency_max_s"] * 1000, 3), "ms")
    print("Intervalle moyen :", round(metadata["host_interval_mean_s"] * 1000, 3), "ms")
    print("RÃ©sultats :", OUT)


if __name__ == "__main__":
    main()
