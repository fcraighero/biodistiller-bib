"""Five-seed benchmark and control comparisons in MCC or R² units."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from biodistiller import paths
from biodistiller.analysis.teacher_ranks import RUN_TABLES, TASKS_4, TASKS_6

DEFAULT = "EnsRNA RKD-DA+KD"
CONTROLS = ("Self RKD-DA+KD", "Self-ensemble RKD-DA+KD", "Label smoothing")
SEEDS = (1, 2, 3, 4, 42)


def scores(student, model):
    grid = pd.read_parquet(paths.RESULTS / RUN_TABLES[model])
    arms = {"baseline": "Baseline", DEFAULT: DEFAULT}
    bench = grid[grid.configuration.isin(arms)]
    refs = pd.DataFrame({"task": bench["task"], "arm": bench.configuration.map(arms),
                         "seed": bench["seed"], "score": bench.test_MCC.fillna(bench.test_R2)})
    controls = pd.read_csv(paths.TABLES / f"control_runs_{student.lower()}.csv")
    runs = pd.concat([refs, controls], ignore_index=True)
    return checked_scores(runs)


def checked_scores(runs):
    expected = {(task, arm, seed) for arm in ("Baseline", DEFAULT, *CONTROLS)
                for task in (TASKS_4 if arm == "Label smoothing" else TASKS_6) for seed in SEEDS}
    scores = runs.set_index(["task", "arm", "seed"], verify_integrity=True).score
    if set(scores.index) != expected or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per task, arm and benchmark seed")
    return scores.sort_index()


def pool(delta, se):
    """Random effects with REML heterogeneity and a Hartung–Knapp interval."""
    variance = se ** 2

    def objective(tau2):
        weights = 1 / (variance + tau2)
        residual = delta - np.average(delta, weights=weights)
        return np.log(variance + tau2).sum() + np.log(weights.sum()) + weights @ residual ** 2

    fit = optimize.minimize_scalar(objective, bounds=(0, max(10 * delta.var(), 1e-6)), method="bounded")
    if not fit.success:
        raise RuntimeError(fit.message)
    tau2 = 0 if objective(0) <= fit.fun else fit.x
    weights = 1 / (variance + tau2)
    mean = np.average(delta, weights=weights)
    df = len(delta) - 1
    error = np.sqrt(np.average((delta - mean) ** 2, weights=weights) / df)
    half = stats.t.ppf(0.975, df) * error
    return dict(k=len(delta), pooled=mean, ci_lo=mean - half, ci_hi=mean + half,
                p=2 * stats.t.sf(abs(mean / error), df), tau=np.sqrt(tau2))


def main():
    rows, summaries = [], []
    for student, model in [("CNN", "cnn"), ("ExplaiNN", "explainn")]:
        runs = scores(student, model)
        for arm in (DEFAULT, *CONTROLS):
            ref = "Baseline" if arm == DEFAULT else DEFAULT
            tests = []
            for task in TASKS_4 if arm == "Label smoothing" else TASKS_6:
                a, b = runs.loc[task, arm].to_numpy(), runs.loc[task, ref].to_numpy()
                test = stats.ttest_ind(a, b, equal_var=False)
                lo, hi = test.confidence_interval()
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                tests.append(dict(student=student, task=task, arm=arm, vs=ref, n_a=len(a), n_b=len(b),
                                  delta=a.mean() - b.mean(), se=se, ci_lo=lo, ci_hi=hi, p_t=test.pvalue))
            table = pd.DataFrame(tests)
            table["q_t"] = stats.false_discovery_control(table.p_t)
            rows.append(table)
            summaries.append(dict(student=student, arm=arm, vs=ref,
                                  **pool(table.delta.to_numpy(), table.se.to_numpy())))
    pd.concat(rows).to_csv(paths.TABLES / "control_stats_per_task.csv", index=False)
    pd.DataFrame(summaries).to_csv(paths.TABLES / "control_stats_pooled.csv", index=False)


if __name__ == "__main__":
    main()
