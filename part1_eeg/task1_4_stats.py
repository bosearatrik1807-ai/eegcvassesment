"""Statistical check for Task 1.4.1: is 58% on 45 trials above chance?"""
import json
import math
from scipy.stats import binomtest, binom


def main():
    n = 45
    acc = 0.58
    k = round(acc * n)  # 26/45 = 0.5778
    test_gt = binomtest(k, n, p=0.5, alternative="greater")
    test_two = binomtest(k, n, p=0.5, alternative="two-sided")
    # Smallest k with one-sided p < 0.05 and two-sided p < 0.05
    min_k_one = next(i for i in range(n + 1) if binomtest(i, n, p=0.5, alternative="greater").pvalue < 0.05)
    min_k_two = next(i for i in range(n // 2, n + 1) if binomtest(i, n, p=0.5, alternative="two-sided").pvalue < 0.05)
    ci_95_two = binom.interval(0.95, n, 0.5)
    out = {
        "n_trials": n,
        "observed_acc_pct": 58.0,
        "closest_k": k,
        "k_over_n": round(k / n, 4),
        "p_value_one_sided_greater": round(float(test_gt.pvalue), 4),
        "p_value_two_sided": round(float(test_two.pvalue), 4),
        "significant_at_0.05_one_sided": bool(test_gt.pvalue < 0.05),
        "significant_at_0.05_two_sided": bool(test_two.pvalue < 0.05),
        "min_k_for_p_lt_0.05_one_sided": min_k_one,
        "min_acc_for_p_lt_0.05_one_sided": round(min_k_one / n, 4),
        "min_k_for_p_lt_0.05_two_sided": min_k_two,
        "min_acc_for_p_lt_0.05_two_sided": round(min_k_two / n, 4),
        "chance_95pct_interval_counts": [int(ci_95_two[0]), int(ci_95_two[1])],
        "chance_95pct_interval_acc": [round(ci_95_two[0] / n, 4), round(ci_95_two[1] / n, 4)],
        "binomial_sd_acc": round(math.sqrt(0.25 / n), 4),
    }
    with open("task1_4_stats.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
