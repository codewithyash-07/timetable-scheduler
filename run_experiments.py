import os
import copy
import statistics
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import TimetableDataLoader
from src.evaluator import TimetableEvaluator
from src.genetic_algo import GeneticTimetableSolver
from src.simulated_annealing import SimulatedAnnealingSolver
from src.rescheduler import MinimalChangeRescheduler


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


def run_multi_seed_benchmark(evaluator, seeds=(10, 20, 30, 42, 99)):
    print("\n--- 1. Running Multi-Seed Benchmark (GA vs SA) ---")
    records = []
    ga_hist_sample = None
    sa_hist_sample = None
    best_ga_res = None
    best_sa_res = None

    for s in seeds:
        ga = GeneticTimetableSolver(evaluator, pop_size=25, generations=50, mutation_rate=0.10, seed=s).solve()
        sa = SimulatedAnnealingSolver(evaluator, initial_temp=500.0, cooling_rate=0.995, max_iterations=2500, seed=s).solve()

        records.append({
            "Algorithm": "Genetic Algorithm (GA)",
            "Seed": s,
            "Runtime (s)": ga["runtime_sec"],
            "Hard Violations": ga["metrics"]["hard_violations"],
            "Soft Penalty": ga["metrics"]["soft_penalty"],
            "Total Cost": ga["metrics"]["total_cost"],
        })
        records.append({
            "Algorithm": "Simulated Annealing (SA)",
            "Seed": s,
            "Runtime (s)": sa["runtime_sec"],
            "Hard Violations": sa["metrics"]["hard_violations"],
            "Soft Penalty": sa["metrics"]["soft_penalty"],
            "Total Cost": sa["metrics"]["total_cost"],
        })

        if ga_hist_sample is None or ga["metrics"]["total_cost"] < best_ga_res["metrics"]["total_cost"]:
            ga_hist_sample = ga["history"]
            best_ga_res = ga
        if sa_hist_sample is None or sa["metrics"]["total_cost"] < best_sa_res["metrics"]["total_cost"]:
            sa_hist_sample = sa["history"]
            best_sa_res = sa

    df = pd.DataFrame(records)
    summary = df.groupby("Algorithm").agg(
        Mean_Runtime=("Runtime (s)", "mean"),
        Std_Runtime=("Runtime (s)", "std"),
        Mean_Hard=("Hard Violations", "mean"),
        Min_Hard=("Hard Violations", "min"),
        Mean_Soft=("Soft Penalty", "mean"),
        Min_Soft=("Soft Penalty", "min"),
        Mean_Total_Cost=("Total Cost", "mean"),
        Std_Total_Cost=("Total Cost", "std"),
    ).round(2)

    print(summary)
    df.to_csv("results/multi_seed_raw.csv", index=False)
    summary.to_csv("results/multi_seed_summary.csv")
    return summary, ga_hist_sample, sa_hist_sample, best_ga_res, best_sa_res


def run_scalability_test(base_data):
    print("\n--- 2. Running Scalability Test (50%, 75%, 100% Dataset) ---")
    all_sections = sorted(list(base_data["sections"].keys()))
    fractions = [0.50, 0.75, 1.00]
    scale_rows = []

    for frac in fractions:
        k = max(1, int(len(all_sections) * frac))
        chosen_secs = set(all_sections[:k])

        sub_data = copy.deepcopy(base_data)
        sub_data["sections"] = {s: v for s, v in base_data["sections"].items() if s in chosen_secs}
        sub_data["offerings"] = [o for o in base_data["offerings"] if o["section_id"] in chosen_secs]

        ev = TimetableEvaluator(sub_data)
        ga = GeneticTimetableSolver(ev, pop_size=20, generations=40, seed=42).solve()
        sa = SimulatedAnnealingSolver(ev, max_iterations=2000, seed=42).solve()

        scale_rows.append({
            "Scale": f"{int(frac*100)}% ({k} secs / {len(ev.events)} events)",
            "Fraction": int(frac * 100),
            "GA_Runtime": ga["runtime_sec"],
            "SA_Runtime": sa["runtime_sec"],
            "GA_Hard": ga["metrics"]["hard_violations"],
            "SA_Hard": sa["metrics"]["hard_violations"],
            "GA_Soft": ga["metrics"]["soft_penalty"],
            "SA_Soft": sa["metrics"]["soft_penalty"],
        })

    scale_df = pd.DataFrame(scale_rows)
    print(scale_df)
    scale_df.to_csv("results/scalability_results.csv", index=False)
    return scale_df


def run_parameter_sensitivity(evaluator):
    print("\n--- 3. Running Parameter Sensitivity Study ---")
    param_rows = []

    for mut in [0.05, 0.10, 0.20]:
        res = GeneticTimetableSolver(evaluator, pop_size=20, generations=40, mutation_rate=mut, seed=42).solve()
        param_rows.append({
            "Algorithm": "GA",
            "Parameter": f"mutation_rate={mut}",
            "Runtime (s)": res["runtime_sec"],
            "Hard": res["metrics"]["hard_violations"],
            "Soft": res["metrics"]["soft_penalty"],
            "Total Cost": res["metrics"]["total_cost"],
        })

    for cool in [0.985, 0.995, 0.998]:
        res = SimulatedAnnealingSolver(evaluator, initial_temp=500.0, cooling_rate=cool, max_iterations=2500, seed=42).solve()
        param_rows.append({
            "Algorithm": "SA",
            "Parameter": f"cooling_rate={cool}",
            "Runtime (s)": res["runtime_sec"],
            "Hard": res["metrics"]["hard_violations"],
            "Soft": res["metrics"]["soft_penalty"],
            "Total Cost": res["metrics"]["total_cost"],
        })

    param_df = pd.DataFrame(param_rows)
    print(param_df)
    param_df.to_csv("results/parameter_sensitivity.csv", index=False)
    return param_df


def run_rescheduling_experiment(evaluator, best_schedule):
    print("\n--- 4. Running Dynamic Re-Scheduling Experiment ---")
    repairer = MinimalChangeRescheduler(evaluator)
    res_room = repairer.reschedule(best_schedule, closed_room="F4")
    sample_teacher = evaluator.events[0]["teacher_name"]
    res_teacher = repairer.reschedule(best_schedule, unavailable_teacher=sample_teacher)

    rep_df = pd.DataFrame([
        {
            "Scenario": "Room Closure (Room F4)",
            "Affected Events": res_room["affected_count"],
            "Repair Runtime (s)": res_room["runtime_sec"],
            "Perturbation Penalty": res_room["metrics"]["perturbation_penalty"],
            "Post-Repair Hard Violations": res_room["metrics"]["hard_violations"],
        },
        {
            "Scenario": f"Teacher Absence ({sample_teacher})",
            "Affected Events": res_teacher["affected_count"],
            "Repair Runtime (s)": res_teacher["runtime_sec"],
            "Perturbation Penalty": res_teacher["metrics"]["perturbation_penalty"],
            "Post-Repair Hard Violations": res_teacher["metrics"]["hard_violations"],
        },
    ])
    print(rep_df)
    rep_df.to_csv("results/rescheduling_results.csv", index=False)
    return rep_df


def generate_plots(ga_hist, sa_hist, scale_df, best_ga_res, best_sa_res):
    # Plot 1: Normalized Convergence Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ga_df = pd.DataFrame(ga_hist)
    sa_df = pd.DataFrame(sa_hist)

    ax1.plot(ga_df["iteration"], ga_df["best_cost"], color="#1f77b4", linewidth=2, label="GA Best Cost")
    ax1.set_title("Genetic Algorithm Convergence")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Total Objective Cost")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(sa_df["iteration"], sa_df["best_cost"], color="#ff7f0e", linewidth=2, label="SA Best Cost")
    ax2.set_title("Simulated Annealing Convergence")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Total Objective Cost")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results/convergence_comparison.png", dpi=300)
    plt.close()

    # Plot 2: Scalability Runtime & Hard Violations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    x = scale_df["Fraction"]

    ax1.plot(x, scale_df["GA_Runtime"], marker="o", linewidth=2, label="GA Runtime (s)")
    ax1.plot(x, scale_df["SA_Runtime"], marker="s", linewidth=2, label="SA Runtime (s)")
    ax1.set_title("Runtime Scalability Across Dataset Sizes")
    ax1.set_xlabel("Dataset Size (%)")
    ax1.set_ylabel("Runtime (Seconds)")
    ax1.set_xticks([50, 75, 100])
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(x, scale_df["GA_Soft"], marker="o", linewidth=2, label="GA Soft Penalty")
    ax2.plot(x, scale_df["SA_Soft"], marker="s", linewidth=2, label="SA Soft Penalty")
    ax2.set_title("Soft Penalty Scalability")
    ax2.set_xlabel("Dataset Size (%)")
    ax2.set_ylabel("Soft Constraint Penalty")
    ax2.set_xticks([50, 75, 100])
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results/scalability_analysis.png", dpi=300)
    plt.close()

    # Plot 3: Soft Penalty Breakdown Comparison
    ga_soft = best_ga_res["metrics"]["soft_breakdown"]
    sa_soft = best_sa_res["metrics"]["soft_breakdown"]
    categories = list(ga_soft.keys())
    ga_vals = [ga_soft[k] for k in categories]
    sa_vals = [sa_soft[k] for k in categories]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    idx = range(len(categories))
    width = 0.36
    ax.bar([i - width / 2 for i in idx], ga_vals, width=width, label="Genetic Algorithm (GA)", color="#1f77b4")
    ax.bar([i + width / 2 for i in idx], sa_vals, width=width, label="Simulated Annealing (SA)", color="#ff7f0e")
    ax.set_title("Soft Constraint Penalty Breakdown (GA vs SA)")
    ax.set_xticks(list(idx))
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_ylabel("Weighted Penalty Score")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig("results/soft_penalty_breakdown.png", dpi=300)
    plt.close()
    print("\nSaved high-resolution plots in 'results/' folder!")


if __name__ == "__main__":
    ensure_results_dir()
    data = TimetableDataLoader("data").load_all()
    evaluator = TimetableEvaluator(data)

    summary, ga_hist, sa_hist, best_ga, best_sa = run_multi_seed_benchmark(evaluator)
    scale_df = run_scalability_test(data)
    param_df = run_parameter_sensitivity(evaluator)
    rep_df = run_rescheduling_experiment(evaluator, best_ga["schedule"])
    generate_plots(ga_hist, sa_hist, scale_df, best_ga, best_sa)
    print("\nAll Task 4 experiments completed successfully!")