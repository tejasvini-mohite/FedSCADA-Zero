"""
Reproducible CLI Runner for Controlled Held-Out Attack Family Zero-Day Experiment.

Runs anti-leakage checks, reconstructs 44-feature test inputs from raw_numeric/test_raw.npy,
evaluates Centralized, IID FedAvg, and Non-IID FedAvg models on all 4 protocol-signature
attack families, and exports JSON + CSV results to results/zeroday_experiment/.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data.zeroday_experiment import run_controlled_zeroday_experiment, ZERODAY_RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description="Run Controlled Held-Out Zero-Day Attack Experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(ZERODAY_RESULTS_DIR))
    args = parser.parse_args()

    print("=" * 72)
    print("FEDSCADA-ZERO: CONTROLLED HELD-OUT ZERO-DAY EXPERIMENT")
    print("=" * 72)

    payload = run_controlled_zeroday_experiment(output_dir=Path(args.output), seed=args.seed)
    lv = payload["leakage_verification"]
    print(f"Leakage checks passed: {lv['leakage_checks_passed']}")
    print(f"Train samples (100% benign): {lv['train_samples']:,} (attacks={lv['train_attack_samples']})")
    print(f"Val samples   (100% benign): {lv['val_samples']:,} (attacks={lv['val_attack_samples']})")
    print(f"Test samples  (mixed):       {lv['test_samples']:,} (benign={lv['test_benign_samples']:,}, attack={lv['test_attack_samples']:,})")
    print(f"Eval subset   (44-feat):     {payload['eval_sample_counts']['mixed_total']:,} flows")
    print("\nAttack Family Counts:")
    for fam, cnt in payload["family_counts"].items():
        print(f"  - {fam:<35}: {cnt:,}")

    print("\nZero-Day vs Benign Results Summary:")
    for fam, exp in payload["experiments"].items():
        print(f"\n[Held-Out Family: {fam} ({exp['heldout_samples']:,} flows)]")
        for m_name, m_res in exp["models"].items():
            zd = m_res["zero_day_vs_benign"]
            print(
                f"  {m_name:<25} | Prec: {zd['precision']*100:6.2f}% | Rec: {zd['recall']*100:6.2f}% | "
                f"F1: {zd['f1_score']*100:6.2f}% | FPR: {zd['fpr']*100:5.2f}% | ROC-AUC: {zd['roc_auc']:.4f} | PR-AUC: {zd['pr_auc']:.4f}"
            )

    print(f"\nSaved JSON and CSV outputs to: {args.output}")


if __name__ == "__main__":
    main()
