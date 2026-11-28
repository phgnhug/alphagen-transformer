# Top-k / drop-n backtest of final alpha pools on the test period (2020-2021), singly and as
# seed ensembles, with the settings of the authors' backtest.py: k=50, n=5, deal at close,
# 0.15% cost each way (min 5 CNY), 1e8 CNY account, no trading at +-9.5% or when suspended.
# Our Qlib data has no $change field, so the price limit is given as an expression on $close.
# Usage: python scripts/backtest_pools.py <index> <benchmark> <out_dir> <group>=<glob>[,<glob>...] ...
#   e.g. python scripts/backtest_pools.py csi300 SH000300 results/backtest "lstm=pools/seed?_*.json"
import glob, json, os, sys, warnings
import pandas as pd
import torch
from qlib.backtest import backtest, executor as exec
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy
from alphagen.data.expression import *
from alphagen.data.parser import ExpressionParser
from alphagen.utils.pytorch_utils import normalize_by_day
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import StockData, initialize_qlib

PARSER = ExpressionParser(Operators, ignore_case=True, non_positive_time_deltas_allowed=False,
                          additional_operator_mapping={"Max": [Greater], "Min": [Less], "Delta": [Sub]})
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
START, END = "2020-01-01", "2021-12-31"
TOP_K, N_DROP = int(os.environ.get("TOP_K", 50)), int(os.environ.get("N_DROP", 5))
CHANGE = "$close/Ref($close,1)-1"
LIMIT = (f"Ge({CHANGE},0.095)", f"Le({CHANGE},-0.095)")

index, benchmark, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
groups = [a.split("=", 1) for a in sys.argv[4:]]
initialize_qlib(os.path.expanduser("~/.qlib/qlib_data/cn_data_2023ref"))
data = StockData(index, START, END, device=DEVICE)
calc = QLibStockDataCalculator(data, None)
os.makedirs(out_dir, exist_ok=True)


def pool_value(path: str) -> torch.Tensor:
    p = json.load(open(path))
    with torch.no_grad():
        return normalize_by_day(calc.make_ensemble_alpha([PARSER.parse(e) for e in p["exprs"]], p["weights"]))


def run(value: torch.Tensor) -> pd.DataFrame:
    pred = data.make_dataframe(value)["0"].dropna().sort_index()
    dates = pred.index.get_level_values(0).unique()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        strategy = TopkDropoutStrategy(signal=pred, topk=TOP_K, n_drop=N_DROP,
                                       only_tradable=True, forbid_all_trade_at_limit=True)
        executor = exec.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
        metrics = backtest(strategy=strategy, executor=executor, start_time=dates[0], end_time=dates[-2],
                           account=100_000_000, benchmark=benchmark,
                           exchange_kwargs={"limit_threshold": LIMIT, "deal_price": "close",
                                            "open_cost": 0.0015, "close_cost": 0.0015, "min_cost": 5})[0]
    return metrics["1day"][0]


def summary(report: pd.DataFrame) -> dict:
    net = risk_analysis(report["return"] - report["cost"])["risk"]
    exc = risk_analysis(report["return"] - report["bench"] - report["cost"])["risk"]
    bench = risk_analysis(report["bench"])["risk"]
    return {"annual_return": net["annualized_return"], "sharpe": net["information_ratio"],
            "max_drawdown": net["max_drawdown"], "excess_return": exc["annualized_return"],
            "information_ratio": exc["information_ratio"], "excess_max_drawdown": exc["max_drawdown"],
            "bench_return": bench["annualized_return"], "turnover": report["turnover"].mean()}


rows, curves = [], {}
for name, pattern in groups:
    paths = sorted(p for pat in pattern.split(",") for p in glob.glob(pat))
    print(f"\n== {name}: {len(paths)} pools", flush=True)
    values = [pool_value(p) for p in paths]
    runs = [(next(t for t in os.path.basename(p).split("_") if t.startswith("seed")), v)
            for p, v in zip(paths, values)]
    runs.append(("ensemble", normalize_by_day(torch.stack(values).nanmean(0))))
    for label, v in runs:
        report = run(v)
        s = summary(report)
        rows.append({"group": name, "run": label, **s})
        print(f"  {label:9s} ann {s['annual_return']:+.3f}  excess {s['excess_return']:+.3f}  "
              f"IR {s['information_ratio']:.2f}  sharpe {s['sharpe']:.2f}  MDD {s['max_drawdown']:.3f}  "
              f"bench {s['bench_return']:+.3f}", flush=True)
        if label == "ensemble" or len(paths) == 1:
            curves[f"{name}_{label}"] = (1 + report["return"] - report["cost"]).cumprod()
            curves["benchmark"] = (1 + report["bench"]).cumprod()

df = pd.DataFrame(rows)
df.to_csv(f"{out_dir}/backtest_{index}_k{TOP_K}_n{N_DROP}.csv", index=False)
pd.DataFrame(curves).to_csv(f"{out_dir}/curves_{index}_k{TOP_K}_n{N_DROP}.csv")
singles = df[df.run != "ensemble"].groupby("group").mean(numeric_only=True)
print("\nMean of single seeds per group:")
print(singles.round(4).to_string())
