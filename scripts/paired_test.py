# Paired comparison of two seed groups from an ensemble.py log (test segment): mean IC and
# Rank IC, paired t-test and Wilcoxon signed-rank test over matched seeds, 95% CI, wins.
# Usage: python scripts/paired_test.py <ensemble log> <group A> <group B>
#   e.g. python scripts/paired_test.py logs/ag-ens2_1.log csi500_transformer_20 csi500_lstm_20
import re, sys
import numpy as np
from scipy import stats

log, group_a, group_b = sys.argv[1:4]
seeds, group = {}, None
for line in open(log):
    m = re.match(r"== (\S+): \d+ pools", line)
    if m:
        group = m.group(1)
        continue
    m = re.match(r"\s+test \S*seed(\d+)_\S+\s+IC (\S+)\s+RankIC (\S+)", line)
    if m and group:
        seeds.setdefault(group, {})[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))

a, b = seeds[group_a], seeds[group_b]
common = sorted(set(a) & set(b))
print(f"{group_a} vs {group_b}: {len(common)} matched seeds")
for k, name in [(0, "IC"), (1, "RankIC")]:
    x = np.array([a[s][k] for s in common])
    y = np.array([b[s][k] for s in common])
    d = x - y
    lo, hi = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
    print(f"  {name:6s} A {x.mean():.4f}  B {y.mean():.4f}  diff {d.mean():+.4f}"
          f"  95% CI [{lo:+.4f}, {hi:+.4f}]  t-test p {stats.ttest_rel(x, y).pvalue:.3f}"
          f"  Wilcoxon p {stats.wilcoxon(x, y).pvalue:.3f}  A higher on {(d > 0).sum()}/{len(d)}")
