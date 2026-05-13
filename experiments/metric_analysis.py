#!/usr/bin/env python3
"""
Unified Metric Analysis Tool for FBool.
Computes and analyzes complexity metrics for Boolean functions.
This script provides the experimental backbone for the thesis, analyzing correlations 
between communication-theoretic metrics and minimal circuit gate counts.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Tuple, Union, Callable

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.stats import pearsonr, spearmanr

# Machine Learning libraries for predictive modeling and feature analysis
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error
    from sklearn.tree import DecisionTreeClassifier, export_text
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Native Rust-optimized FBool library
try:
    import fbool
    FBOOL_AVAILABLE = True
except ImportError:
    FBOOL_AVAILABLE = False
    print("Warning: fbool Python bindings not available. Install with: pip install -e fbool-py")

EPS = 1e-6
# List of metrics to be analyzed in the study
METRICS = [
    "log_rank", "binary_rank", "entanglement", "entanglement_entropy", "entropy", "influence",
    "degree", "nonlinearity", "certificate", "spectral_entropy",
    "lempel_ziv", "decision_tree", "permutations", "impartiality", "hee",
    "counting", "repetitiveness"
]

# Mapping internal keys to human-readable names for thesis tables
METRIC_NAMES = {
    "log_rank": "Log-Rank",
    "binary_rank": "Binary-Rank",
    "entanglement": "Count-based Entanglement",
    "entanglement_entropy": "Entropy-based Entanglement",
    "entropy": "Shannon Entropy",
    "partition_entropy": "Partition Entropy",
    "influence": "Sensitivity",
    "degree": "Degree",
    "nonlinearity": "Nonlinearity",
    "certificate": "Certificate",
    "spectral_entropy": "Spectral Entropy",
    "lempel_ziv": "Lempel-Ziv",
    "decision_tree": "ROBDD Size",
    "permutations": "Permutations",
    "impartiality": "Impartiality",
    "hee": "HEE (Hierarchical)",
    "counting": "Counting",
    "repetitiveness": "Repetitiveness"
}

def global_shannon_entropy(f: "fbool.FBool") -> float:
    """Computes the global Shannon Entropy of the truth table."""
    n = f.n_vars()
    c = f.counting()
    p = c / (2**n)
    if p <= 0 or p >= 1:
        return 0.0
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

def compute_all_metrics(
    f: "fbool.FBool",
    fast: bool = False
) -> Dict[str, Any]:
    """
    Computes all available metrics for a single function instance.
    Includes both high-level informational metrics and structural state-space metrics.
    'fast' mode skips computationally expensive metrics for large N.
    """
    n = f.n_vars()

    m: Dict[str, Any] = {
        "gates": f.minimal_gates() if n <= 5 else None,
        "log_rank": f.log_rank(),
        "binary_rank": f.binary_rank() if not fast else 0,
        "entanglement": f.entanglement() if not fast else 0,
        "entanglement_entropy": f.entropy(),
        "entropy": global_shannon_entropy(f),
        "influence": f.total_influence(),
        "degree": f.degree(),
        "nonlinearity": f.no_linearity(),
        "certificate": f.certificate_complexity() if n <= 10 else 0,
        "spectral_entropy": f.spectral_entropy(),
        "lempel_ziv": f.lempel_ziv_complexity() if n <= 12 else 0,
        "decision_tree": f.decision_tree_complexity() if n <= 5 or (n <= 12 and not fast) else 0,
        "permutations": f.permutations_metric() if n <= 5 or (n <= 10 and not fast) else 0,
        "impartiality": f.impartiality() if n <= 5 or (n <= 12 and not fast) else 0.0,
        "hee": f.hee() if n <= 5 or (n <= 21 and not fast) else 0.0,
        "counting": f.counting(),
        "repetitiveness": f.repetitiveness()
    }

    return m

def load_dataset(path: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Loads and cleans a Parquet dataset of Boolean functions.
    Handles field remapping (e.g., 'min_gates' -> 'gates') to ensure backward compatibility.
    """
    if not os.path.exists(path):
        print(f"Error: File {path} not found.")
        sys.exit(1)

    df = pd.read_parquet(path)

    # Recompute HEE if missing (essential for the HEE ablation study)
    if "hee" not in df.columns and "hex" in df.columns:
        print("HEE metric missing from dataset. Computing using native Rust core...")
        n_vars = df["n_vars"].iloc[0] if "n_vars" in df.columns else 5
        df["hee"] = df["hex"].apply(lambda h: fbool.FBool.from_number(int(h, 16), n_vars).hee())

    # Recompute Log-Rank if missing
    if "log_rank" not in df.columns and "hex" in df.columns:
        print("Log-Rank metric missing from dataset. Computing using native Rust core...")
        n_vars = df["n_vars"].iloc[0] if "n_vars" in df.columns else 5
        df["log_rank"] = df["hex"].apply(lambda h: fbool.FBool.from_number(int(h, 16), n_vars).log_rank())

    # Recompute Binary-Rank if missing
    if "binary_rank" not in df.columns and "hex" in df.columns:
        print("Binary-Rank metric missing from dataset. Computing using native Rust core...")
        n_vars = df["n_vars"].iloc[0] if "n_vars" in df.columns else 5
        df["binary_rank"] = df["hex"].apply(lambda h: fbool.FBool.from_number(int(h, 16), n_vars).binary_rank())

    # Standardize column names across different experimental runs
    if "min_gates" in df.columns and "gates" not in df.columns:
        df["gates"] = df["min_gates"]

    if "nolinearity" in df.columns and "nonlinearity" not in df.columns:
        df["nonlinearity"] = df["nolinearity"]

    if "total_influence" in df.columns and "influence" not in df.columns:
        df["influence"] = df["total_influence"]

    df = df.dropna(subset=[m for m in METRICS if m in df.columns])

    available = [m for m in METRICS if m in df.columns]
    return df, available

def evaluate_model(X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray], seed: int = 42) -> Tuple[float, float, float]:
    """
    Trains a Gradient Boosted Decision Tree (GBDT) and returns key regression metrics:
    MAE (Mean Absolute Error), Exact match percentage, and ±1 gate accuracy.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = HistGradientBoostingRegressor(random_state=seed, max_iter=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    pred_int = np.round(y_pred).astype(int)

    mae = mean_absolute_error(y_test, y_pred)
    exact = np.mean(pred_int == y_test) * 100
    p1 = np.mean(np.abs(pred_int - y_test) <= 1) * 100

    return mae, exact, p1

def cmd_analyze(args: argparse.Namespace) -> None:
    """
    Analyzes Pearson correlations, Mutual Information (MI), and fits a Hybrid Product Model.
    This command generates the statistical backbone of Chapter 6 (Results).
    """
    df, metrics = load_dataset(args.input)
    if args.max_gates:
        df = df[df["gates"] <= args.max_gates]
        print(f"\n--- FILTERED ANALYSIS (Gates <= {args.max_gates}, N={len(df)}) ---")

    if "gates" not in df.columns or df["gates"].isna().all():
        print("Error: Dataset lacks ground truth 'gates'.")
        return

    target = df["gates"]

    # Calculate Pearson correlations for all individual metrics
    print("\n--- COMPOSITE METRIC ANALYSIS ---")
    for m in metrics:
        corr, _ = pearsonr(target, df[m])
        print(f"{METRIC_NAMES[m]:<20} | Pearson (r): {corr:.4f}")

    # Solve for the Linear Ensemble (weighted combination of all metrics)
    df_norm = (df[metrics] - df[metrics].mean()) / df[metrics].std()
    y_norm = (target - target.mean()) / target.std()
    w, _, _, _ = lstsq(df_norm.values, y_norm.values, cond=None)
    corr_lin, _ = pearsonr(target, np.dot(df_norm.values, w))
    print(f"\nLinear Ensemble Corr (Pearson): {corr_lin:.4f}")

    # Estimate Mutual Information in bits (captures non-linear dependencies)
    print("\n--- MUTUAL INFORMATION ANALYSIS ---")
    print(f"{'Metric':<20} | {'MI (bits)':<12} | {'Normalized MI':<12}")
    print("-" * 50)
    sample_idx = np.random.choice(len(df), min(50000, len(df)), replace=False)
    for m in metrics:
        mi = mutual_info_regression(df[[m]].iloc[sample_idx].values, target.iloc[sample_idx].values.ravel(), random_state=42, n_neighbors=5)[0] / np.log(2)
        normalized_mi = mi / (target.std() + EPS)
        print(f"{METRIC_NAMES[m]:<20} | {mi:<12.4f} | {normalized_mi:<12.4f}")

    # Pairwise MI to detect redundancy between metrics
    print("\n--- PAIRWISE METRIC MUTUAL INFORMATION (Top 10) ---")
    n_metrics = len(metrics)
    mi_matrix = np.zeros((n_metrics, n_metrics))
    for i in range(n_metrics):
        for j in range(i + 1, n_metrics):
            mi = mutual_info_regression(df[[metrics[i]]].iloc[sample_idx].values, df[metrics[j]].iloc[sample_idx].values.ravel(), random_state=42, n_neighbors=5)[0] / np.log(2)
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi

    pairs = []
    for i in range(n_metrics):
        for j in range(i + 1, n_metrics):
            pairs.append((METRIC_NAMES[metrics[i]], METRIC_NAMES[metrics[j]], mi_matrix[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    for m1, m2, mi in pairs[:10]:
        print(f"{m1} -- {m2}: {mi:.4f} bits")

    # Full Spearman matrix to see monotonic relationships between metrics
    print("\n--- SPEARMAN CORRELATION MATRIX ---")
    n_metrics = len(metrics)
    spearman_matrix = np.zeros((n_metrics, n_metrics))
    for i in range(n_metrics):
        for j in range(i, n_metrics):
            rho, _ = spearmanr(df[metrics[i]], df[metrics[j]])
            spearman_matrix[i, j] = rho
            spearman_matrix[j, i] = rho

    col_width = 12
    header = f"{'':>{col_width}} " + " ".join(f"{METRIC_NAMES[m]:<{col_width}}" for m in metrics)
    print(header)
    print("-" * len(header))
    for i, m in enumerate(metrics):
        row = f"{METRIC_NAMES[m]:<{col_width}} "
        for j in range(n_metrics):
            row += f"{spearman_matrix[i, j]:12.4f} "
        print(row)

    # Hybrid Product Model: G ≈ K * M1^w1 * M2^w2 ... (Log-linear regression)
    # Matches the formula in Section 6.4.1
    core = ["entropy", "log_rank", "decision_tree", "lempel_ziv"]
    available_core = [m for m in core if m in metrics]
    if available_core:
        log_y, log_X = np.log(target + EPS), np.log(df[available_core].values + EPS)
        w_p, _, _, _ = lstsq(np.hstack([log_X, np.ones((len(df), 1))]), log_y, cond=None)
        pred = np.exp(np.dot(np.hstack([log_X, np.ones((len(df), 1))]), w_p))

        print(f"\n--- HYBRID PRODUCT MODEL (G ≈ K * Π M_i^w_i) ---")
        print(f"Hybrid Model Pearson Corr: {pearsonr(target, pred)[0]:.4f}")

        formula = f"G ≈ {np.exp(w_p[-1]):.3f}"
        for i, m in enumerate(available_core):
            formula += f" * {METRIC_NAMES[m]} ^{w_p[i]:.3f}"
        print(f"Formula: {formula}")

def calculate_bayes_limit(df: pd.DataFrame, features: List[str], target: str) -> float:
    """Calculates the theoretical maximum accuracy (Bayes limit) for a given set of features."""
    # Group by feature vectors and find the most frequent class in each group
    groups = df.groupby(features)[target].agg(lambda x: x.value_counts().iloc[0])
    return groups.sum() / len(df)

def cmd_trees(args: argparse.Namespace) -> None:
    """
    Evaluates complex machine learning models (LightGBM, Decision Trees) 
    to determine the accuracy ceiling and efficiency of the metric suite.
    """
    if not SKLEARN_AVAILABLE: return print("Error: scikit-learn missing.")
    df, metrics = load_dataset(args.input)
    if "gates" not in df.columns: return print("Error: No 'gates' column.")

    # Task 1: Binary classification (is the function hard? Gates >= 10)
    df['binary_target'] = (df['gates'] >= 10).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(df[metrics], df['binary_target'], test_size=0.2, random_state=42)

    # Gradient Boosting (LightGBM proxy)
    model = HistGradientBoostingRegressor(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    preds = (model.predict(X_test) >= 0.5).astype(int)
    acc_lgbm = np.mean(preds == y_test)

    # Interpretable Decision Tree (for extracting rules)
    dt = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt.fit(X_train, y_train)
    acc_dt = dt.score(X_test, y_test)

    # Bayes Limit Analysis (Section 6.1.2)
    base_metrics = [m for m in metrics if m != "hee"]
    limit_base = calculate_bayes_limit(df, base_metrics, 'binary_target')
    limit_full = calculate_bayes_limit(df, metrics, 'binary_target')

    print(f"\n--- BAYES-OPTIMAL CEILING ANALYSIS ---")
    print(f"Base Suite Limit: {limit_base*100:.2f}%")
    print(f"Full Suite (+HEE) Limit: {limit_full*100:.2f}%")
    print(f"HEE Resolution Gain: +{(limit_full - limit_base)*100:.2f} pp")

    print(f"\n{'Model':<20} | {'Accuracy':<10} | {'vs. Base Limit':<15} | {'Efficiency (η)':<15}")
    print("-" * 75)
    print(f"{'LightGBM':<20} | {acc_lgbm*100:>8.2f}% | {acc_lgbm*100 - limit_base*100:>13.2f} pp | {(acc_lgbm/limit_full)*100:>14.1f}%")
    print(f"{'Decision Tree (d=3)':<20} | {acc_dt*100:>8.2f}% | {acc_dt*100 - limit_base*100:>13.2f} pp | {(acc_dt/limit_full)*100:>14.1f}%")

    print("\nDecision Tree Rules:")
    feature_names = [METRIC_NAMES.get(m, m) for m in metrics]
    print(export_text(dt, feature_names=feature_names))

    # Task 2: Regression for exact gate count
    mae, exact, p1 = evaluate_model(df[metrics], df["gates"])
    
    # Linear Regression Baseline (Table 6.4)
    from sklearn.linear_model import LinearRegression
    X_reg, y_reg = df[metrics], df["gates"]
    X_t, X_v, y_t, y_v = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    lin_reg = LinearRegression().fit(X_t, y_t)
    y_p = lin_reg.predict(X_v)
    mae_l, exact_l, p1_l = mean_absolute_error(y_v, y_p), np.mean(np.round(y_p) == y_v) * 100, np.mean(np.abs(np.round(y_p) - y_v) <= 1) * 100

    print(f"\n--- REGRESSION MODEL COMPARISON (Table 6.4) ---")
    print(f"{'Model':<25} | {'MAE':<8} | {'Exact %':<10} | {'±1 Gate %'}")
    print("-" * 65)
    print(f"{'Linear Regression':<25} | {mae_l:.4f} | {exact_l:>8.2f}% | {p1_l:>8.2f}%")
    print(f"{'Full Suite (GBDT)':<25} | {mae:.4f} | {exact:>8.2f}% | {p1:>8.2f}%")

def cmd_ablation(args: argparse.Namespace) -> None:
    """
    Performs ablation studies to see how different groups of metrics 
    (Structural vs. Information-theoretic) perform in isolation.
    """
    if not SKLEARN_AVAILABLE: return print("Error: scikit-learn missing.")
    df, metrics = load_dataset(args.input)
    if "gates" not in df.columns: return print("Error: No 'gates' column.")
    if args.max_gates: df = df[df["gates"] <= args.max_gates]

    groups: List[Tuple[str, List[str]]] = [
        ("Base (Shannon/Inf)", ["entropy", "influence", "entanglement"]),
        ("Structural (LZ/BDT)", ["lempel_ziv", "decision_tree", "permutations"]),
        ("Algebraic (Rank/Spec)", ["log_rank", "binary_rank", "spectral_entropy"]),
        ("Impartiality (ASV)", ["impartiality"]),
        ("Full Suite", metrics)
    ]

    print(f"\n{'Group':<30} | {'MAE':<8} | {'Exact %':<10} | {'±1 Gate %'}")
    print("-" * 75)
    for name, m_set in groups:
        m_set = [m for m in m_set if m in metrics]
        if not m_set: continue
        mae, exact, p1 = evaluate_model(df[m_set], df["gates"])
        print(f"{name:<30} | {mae:.4f} | {exact:>8.2f}% | {p1:>8.2f}%")

def cmd_hee_ablation(args: argparse.Namespace) -> None:
    """
    Specifically tests the impact of the Hierarchical Entanglement Entropy (HEE) metric.
    Compares a baseline linear ensemble against one augmented with HEE.
    """
    if not SKLEARN_AVAILABLE: return print("Error: scikit-learn missing.")
    df, metrics = load_dataset(args.input)
    if "gates" not in df.columns: return print("Error: No 'gates' column.")

    base_metrics = [m for m in metrics if m != "hee"]

    if not base_metrics: return print("Error: Baseline metrics not found.")

    X_base = df[base_metrics]
    X_full = df[base_metrics + ["hee"]] if "hee" in df.columns else X_base

    print("\n--- HEE Ablation Study ---")
    
    def get_linear_corr(X, y):
        X_norm = (X - X.mean()) / (X.std() + EPS)
        y_norm = (y - y.mean()) / (y.std() + EPS)
        w, _, _, _ = lstsq(X_norm.values, y_norm.values, cond=None)
        corr, _ = pearsonr(y, np.dot(X_norm.values, w))
        return corr

    target = df["gates"]
    corr_base = get_linear_corr(X_base, target)
    print(f"\nBaseline Linear Ensemble Corr: {corr_base:.4f}")

    if "hee" in df.columns:
        corr_full = get_linear_corr(X_full, target)
        print(f"Augmented (+ HEE) Linear Ensemble Corr: {corr_full:.4f}")
        print(f"Gain: +{corr_full - corr_base:.4f}")
    else:
        print("\nNote: HEE not computed for this dataset.")

def cmd_landmark(args: argparse.Namespace) -> None:
    """
    Analyzes specific 'landmark' functions (Majority, Parity, 3-SAT) across 
    the entire metric suite. This generates the Landmark comparison tables.
    """
    n = args.n_vars
    funcs: List[Tuple[str, Callable[[], "fbool.FBool"]]] = [
        ("Majority", lambda: fbool.FBool.majority(n)),
        ("Parity", lambda: fbool.FBool.parity(n)),
        ("Equality", lambda: fbool.FBool.equality(n)),
        ("HWB", lambda: fbool.FBool.hwb(n)),
        ("Clique", lambda: fbool.FBool.clique_nodes(n, 3) if n >= 3 else fbool.FBool.majority(n)),
    ]
    if n % 2 == 0:
        funcs.append((f"Bent-{n}", lambda: fbool.FBool.bent(n)))

    # NP-Complete problems (available at higher N)
    if n == 10:
        funcs.append(("3-SAT-10", lambda: fbool.FBool.sat3(10, 43, 42)))
        funcs.append(("SubsetSum-10", lambda: fbool.FBool.subset_sum(10, 42)))
        funcs.append(("IndepSet-C10", lambda: fbool.FBool.indep_set_c10(4)))

    if hasattr(args, 'function') and args.function:
        funcs = [f for f in funcs if f[0].startswith(args.function)]

    print(f"\n{'Function':<15} | {'Gates':<6} | {'LogR':<6} | {'BinR':<5} | {'Entang':<6} | {'Entr':<6} | {'Sens':<6} | {'LZ':<3} | {'ROBDD':<5} | {'SpecE':<5} | {'Impar':<6}")
    print("-" * 110)
    for name, f_gen in funcs:
        try:
            f = f_gen()
            m = compute_all_metrics(f, fast=getattr(args, 'fast', False))
            gate_str = f"{m['gates']:.0f}" if m['gates'] is not None else "N/A"
            print(f"{name:<15} | {gate_str:<6} | {m['log_rank']:<6.2f} | {m['binary_rank']:<5} | {m['entanglement']:<6} | {m['entropy']:<6.2f} | {m['influence']:<6.3f} | {m['lempel_ziv']:<3} | {m['decision_tree']:<5} | {m['spectral_entropy']:<5.2f} | {m['impartiality']:<6.3f}")
        except Exception as e:
            print(f"{name:<15} | Error: {str(e)}")

def cmd_rarity(args: argparse.Namespace) -> None:
    """
    Calculates the 'Rarity' of functions that are simultaneously highly entangled 
    and highly impartial. This directly addresses the Natural Proofs bypass hypothesis.
    """
    df, metrics = load_dataset(args.input)
    if "entanglement" not in df.columns:
        return print("Error: Dataset lacks required metrics (entanglement).")

    # If impartiality is missing, compute it for a subset to estimate the percentage
    if "impartiality" not in df.columns:
        print("Impartiality missing from dataset. Computing for a sample of 10,000...")
        sample_df = df.sample(n=min(10000, len(df)), random_state=42).copy()

        def compute_imp(n_repr: Union[int, str]) -> float:
            try:
                return fbool.FBool.from_number(int(n_repr), 5).impartiality()
            except:
                return 0.0

        sample_df["impartiality"] = sample_df["npn_repr"].apply(compute_imp)
        df = sample_df

    # Define 'High' complexity as the 80th percentile
    ent_threshold = df["entanglement"].quantile(0.80)
    imp_threshold = df["impartiality"].quantile(0.80)

    high_ent = df["entanglement"] >= ent_threshold
    high_imp = df["impartiality"] >= imp_threshold

    ent_pct = high_ent.mean() * 100
    imp_pct = high_imp.mean() * 100
    intersection = (high_ent & high_imp).mean() * 100

    print("\n--- Natural Proofs Rarity Analysis ---")
    print(f"Total samples analyzed: {len(df)}")
    print(f"High Entanglement (>= {ent_threshold:.2f}): {ent_pct:.2f}%")
    print(f"High Impartiality (>= {imp_threshold:.4f}): {imp_pct:.2f}%")
    print(f"Intersection (Both High): {intersection:.2f}%")

def cmd_pipeline(args: argparse.Namespace) -> None:
    """
    Orchestrates the entire thesis experimental pipeline:
    1. Dataset Generation -> 2. Statistical Modeling -> 3. Ablation -> 4. Landmarks.
    """
    import subprocess

    samples_n5 = args.samples
    output_n5 = os.path.abspath(args.output or "thesis_dataset_n5.parquet")

    print("=== STARTING THESIS CALCULATION PIPELINE ===")

    # 1. Generate large n=5 dataset using Rust generator for performance
    if os.path.exists(output_n5):
        print(f"\n[1/5] skipping generation: {output_n5} already exists.")
    else:
        print(f"\n[1/5] Generating large n=5 dataset ({samples_n5} samples)...")
        try:
            subprocess.run([
                "cargo", "run", "--release", "-p", "fbool-experiments", "--bin", "dataset-generator",
                "--", "--n-vars", "5", "--samples", str(samples_n5), "--output", output_n5
            ], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), check=True)
        except Exception as e:
            print(f"Error running Rust generator: {e}")
            return

    # 2. Statistical Analysis and Models
    print(f"\n[2/5] Running model evaluations on {output_n5}...")
    class Args: pass

    a = Args(); a.input = output_n5; a.max_gates = None
    cmd_analyze(a)

    a = Args(); a.input = output_n5
    cmd_trees(a)

    # 3. Ablation Studies and Rarity
    print("\n[3/5] Running ablation studies...")
    a = Args(); a.input = output_n5; a.max_gates = None
    cmd_ablation(a)
    cmd_hee_ablation(a)
    cmd_rarity(a)

    # 4. Landmark Functions (Scaling study)
    print("\n[4/5] Analyzing Landmark functions (n=6)...")
    a = Args(); a.n_vars = 6; a.fast = True; a.function = None
    cmd_landmark(a)

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Results saved in {output_n5}")

def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="FBool Metric Analysis Tool")
    parser.add_argument("-n", "--n_vars", type=int, default=5)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Setup subparsers for each high-level experimental task
    for cmd in ["analyze", "trees", "ablation", "hee_ablation", "landmark", "rarity", "pipeline"]:
        p = subparsers.add_parser(cmd)
        if cmd in ["landmark"]:
            p.add_argument("--function", type=str, help="Specific function to analyze")
            p.add_argument("--fast", action="store_true", help="Skip slow metrics")
        if cmd in ["pipeline"]:
            p.add_argument("--samples", type=int, default=1000)
            p.add_argument("--output", type=str)
        if cmd in ["analyze", "trees", "ablation", "hee_ablation", "rarity"]:
            p.add_argument("input", type=str)
        if cmd in ["ablation", "analyze", "hee_ablation"]:
            p.add_argument("--max_gates", type=int)

        # Mapping CLI commands to Python functions
        func_map: Dict[str, Callable[[argparse.Namespace], None]] = {
            "analyze": cmd_analyze, "trees": cmd_trees,
            "ablation": cmd_ablation, "hee_ablation": cmd_hee_ablation,
            "landmark": cmd_landmark, "rarity": cmd_rarity,
            "pipeline": cmd_pipeline,
        }
        p.set_defaults(func=func_map[cmd])

    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")

if __name__ == "__main__":
    # Safety check for the native library
    if not FBOOL_AVAILABLE:
        print("Error: fbool Python bindings not available.")
        print("Please install with: pip install -e fbool-py")
        sys.exit(1)
    main()
