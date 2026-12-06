import time
import codecarbon.core.windows_emi as emi


def get_channel():
    for path in emi.list_emi_device_paths():
        names = emi._read_device_channels(path)
        if "RAPL_Package0_PKG" in names:
            return path, names, names.index("RAPL_Package0_PKG")
    raise RuntimeError("Canal RAPL_Package0_PKG introuvable")


def read_energy(path, names, idx):
    return emi._read_device_measurements(path, len(names))[idx]


def busy_work(duration):
    end = time.perf_counter() + duration
    x = 1
    while time.perf_counter() < end:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
    return x


def run_phase(label, path, names, idx, mode):
    duration = 60.0

    # Mesure initiale avant le chronométrage
    first = read_energy(path, names, idx)
    first_energy, first_device_time = first

    reads = 1
    checksum = 0

    host_start = time.perf_counter()
    cpu_start = time.process_time()
    deadline = host_start + duration

    while time.perf_counter() < deadline:
        if mode == "busy":
            checksum ^= busy_work(0.01)

        elif mode == "emi":
            checksum ^= busy_work(0.01)
            read_energy(path, names, idx)
            reads += 1

        else:
            time.sleep(0.05)

    # Arrêt exact du chronométrage avant la lecture finale
    host_end = time.perf_counter()
    cpu_end = time.process_time()

    last_energy, last_device_time = read_energy(path, names, idx)
    reads += 1

    energy_j = (last_energy - first_energy) * 3.6e-9
    emi_s = (last_device_time - first_device_time) * 1e-7
    host_s = host_end - host_start
    cpu_s = cpu_end - cpu_start

    result = {
        "label": label,
        "energy_j": energy_j,
        "emi_s": emi_s,
        "host_s": host_s,
        "cpu_s": cpu_s,
        "reads": reads,
        "power_w": energy_j / emi_s if emi_s > 0 else float("nan"),
    }

    print(f"\n=== {label} ===")
    print(f"Énergie package : {energy_j:.3f} J")
    print(f"Durée EMI       : {emi_s:.6f} s")
    print(f"Durée hôte      : {host_s:.6f} s")
    print(f"Puissance moy.  : {result['power_w']:.4f} W")
    print(f"CPU processus   : {cpu_s:.4f} s")
    print(f"Lectures EMI    : {reads}")
    print(f"Checksum        : {checksum}")

    return result


def main():
    path, names, idx = get_channel()
    print("Canal :", names[idx])

    results = []

    results.append(
        run_phase("A - Repos sans polling", path, names, idx, "idle")
    )

    time.sleep(15)

    results.append(
        run_phase("B - Boucle Python sans EMI", path, names, idx, "busy")
    )

    time.sleep(15)

    results.append(
        run_phase("C - Boucle Python avec EMI", path, names, idx, "emi")
    )

    print("\n=== COMPARAISON ===")
    for r in results:
        print(
            f"{r['label']}: "
            f"{r['power_w']:.4f} W | "
            f"{r['cpu_s']:.3f} s CPU | "
            f"{r['reads']} lectures"
        )


if __name__ == "__main__":
    main()
