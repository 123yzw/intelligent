import sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine

config = get_config()
mgr = HanoiNetworkManager(config)
mgr.load_original_hanoi()
mgr.build_extended_network()
engine = WNTRSimulatorEngine(config)

print("=== verify_pdd_accuracy ===")
r = engine.verify_pdd_accuracy(mgr.wn_extended)
print("  passed:", r["passed"])
print("  max_diff_pct:", r["max_diff_pct"])

print("\n=== verify_leak_model (node 2) ===")
wn = copy.deepcopy(mgr.wn_extended)
r2 = engine.verify_leak_model(wn, "2", 0.005, 0.75)
print("  passed:", r2["passed"])
print("  diff_pct:", r2["diff_pct"])

print("\n=== verify_leak_model (Leak_1) ===")
wn2 = copy.deepcopy(mgr.wn_extended)
r3 = engine.verify_leak_model(wn2, "Leak_1", 0.005, 0.75)
print("  passed:", r3["passed"])
print("  diff_pct:", r3["diff_pct"])

print("\n=== generate_single_case_report ===")
wn3 = copy.deepcopy(mgr.wn_extended)
wn3.get_node("5").add_leak(wn3, area=0.005, discharge_coeff=0.75, start_time=0)
report = engine.generate_single_case_report(wn3, "leak_at_node5")
print("  case_name:", report["case_name"])
print("  accuracy.passed:", report["accuracy"]["passed"])
print("  pdd_accuracy.passed:", report["pdd_accuracy"]["passed"])
print("  mass_conservation.passed:", report["mass_conservation"]["passed"])
print("  overall_passed:", report["overall_passed"])
