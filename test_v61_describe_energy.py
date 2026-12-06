import math
import v6_energy_v61 as v

def make_delta(flags=()):
    return v.CounterDelta(
        i0=0,
        i1=1,
        d_pwh=1_000_000_000,
        d_hns=10_000_000,
        dt_perf_s=1.0,
        latency_a_s=0.0001,
        latency_b_s=0.0001,
        flags=flags,
    )

def make_baseline():
    return v.IdleBaseline(
        windows=[
            v.IdleWindow(2.0, 1.0, 1.0, 2.0, False),
            v.IdleWindow(4.0, 1.0, 1.0, 4.0, False),
        ],
        window_s=1.0,
        origin="test",
    )

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def test_baseline_without_ram():
    row = v.describe_energy(
        make_delta(),
        origin="test",
        baseline=make_baseline(),
    )
    check(row["net_status"] == "computed", "net_status incorrect")
    check(row["energy_cpu_pkg_net_j"] is not None, "net absent")
    check(row["hybrid_status"] == "ram_model_unavailable", "hybrid status incorrect")
    check(row["energy_total_hybrid_j"] is None, "hybrid should be None")
    print("TEST 1 BASELINE SANS RAM : PASS")

def test_ram_without_baseline():
    row = v.describe_energy(
        make_delta(),
        origin="test",
        ram=v.RamModel(2.0, "test model"),
    )
    check(row["net_status"] == "no_baseline", "net status incorrect")
    check(row["energy_cpu_pkg_net_j"] is None, "net should be None")
    check(row["energy_ram_modelled_j"] == 2.0, "RAM model should remain available")
    check(row["hybrid_status"] == "computed_modelled_hybrid", "hybrid status incorrect")
    check(math.isclose(row["energy_total_hybrid_j"], 5.6), "hybrid energy incorrect")
    print("TEST 2 RAM SANS BASELINE : PASS")

def test_baseline_and_ram():
    row = v.describe_energy(
        make_delta(),
        origin="test",
        baseline=make_baseline(),
        ram=v.RamModel(2.0, "test model"),
    )
    check(row["net_status"] == "computed", "net status incorrect")
    check(math.isclose(row["energy_cpu_pkg_net_j"], 0.6), "net energy incorrect")
    check(row["hybrid_status"] == "computed_modelled_hybrid", "hybrid status incorrect")
    check(math.isclose(row["energy_total_hybrid_j"], 5.6), "hybrid energy incorrect")
    print("TEST 3 BASELINE + RAM : PASS")

def test_invalid_cpu_counter():
    row = v.describe_energy(
        make_delta(flags=("counter_decreased",)),
        origin="test",
        baseline=make_baseline(),
        ram=v.RamModel(2.0, "test model"),
    )
    check(row["net_status"] == "invalid_counter", "net status incorrect")
    check(row["energy_cpu_pkg_net_j"] is None, "net should be None")
    check(row["energy_ram_modelled_j"] == 2.0, "RAM energy incorrect")
    check(row["energy_total_hybrid_j"] is None, "hybrid total should be None")
    check(row["hybrid_status"] == "invalid_cpu_pkg_counter", "hybrid status incorrect")
    print("TEST 4 COMPTEUR CPU INVALIDE : PASS")

if __name__ == "__main__":
    test_baseline_without_ram()
    test_ram_without_baseline()
    test_baseline_and_ram()
    test_invalid_cpu_counter()
    print("\nTOUS LES TESTS ONT REUSSI.")
