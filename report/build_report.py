"""Build the static fleet report published on GitHub Pages.

Retrains the models on the committed NASA C-MAPSS FD001 data (deterministic, a few seconds on
CPU) and renders every number, plot and table from that run, so the page cannot drift from the
code. Usage: python -m report.build_report [--out _site]
"""

import argparse
import html
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

from src.anomaly_detection import train_isolation_forest  # noqa: E402
from src.baseline import last_cycle_predictions  # noqa: E402
from src.data_loader import load_data  # noqa: E402
from src.feature_engineering import prepare_features  # noqa: E402
from src.model import train_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data") + "/"
REPO_URL = "https://github.com/rayhanenouri/cmaps-predictive-maintenance"
DASHBOARD_URL = "https://cmaps-predictive-maintenance.onrender.com/"


def status(rul: float) -> str:
    """Same tiers as the dashboard (app.py)."""
    if rul > 50:
        return "HEALTHY"
    return "MONITOR" if rul >= 20 else "CRITICAL"


def rmse(pred, truth) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def r2(pred, truth) -> float:
    return float(1 - np.sum((truth - pred) ** 2) / np.sum((truth - truth.mean()) ** 2))


def precision_recall(flagged, truth, threshold):
    positive = truth < threshold
    tp = int(np.sum(flagged & positive))
    return {
        "threshold": threshold,
        "flagged": int(flagged.sum()),
        "positives": int(positive.sum()),
        "tp": tp,
        "precision": tp / max(1, int(flagged.sum())),
        "recall": tp / max(1, int(positive.sum())),
    }


def run() -> dict:
    """Train everything in a temporary directory so committed artifacts are not touched."""
    cwd = os.getcwd()
    os.chdir(tempfile.mkdtemp())
    try:
        _, xgb_pred, truth, features = train_model(DATA)
        X_train, y_train, X_test, _, _, _ = prepare_features(DATA)
        _, test_df, _ = load_data(DATA)
        truth = np.ravel(np.asarray(truth)).astype(float)

        baselines = {}
        for name, model in (
            ("Mean predictor (naive)", DummyRegressor(strategy="mean")),
            ("Linear regression, same 55 features", LinearRegression()),
        ):
            pred = np.maximum(model.fit(X_train, y_train).predict(X_test), 0)
            pred = last_cycle_predictions(pred, test_df)
            baselines[name] = (rmse(pred, truth), r2(pred, truth))
        baselines["XGBoost (final model)"] = (rmse(xgb_pred, truth), r2(xgb_pred, truth))

        iso = train_isolation_forest(X_train)
        flagged = last_cycle_predictions(iso.predict(X_test), test_df) == -1
    finally:
        os.chdir(cwd)

    error = np.abs(xgb_pred - truth)
    return {
        "pred": xgb_pred,
        "truth": truth,
        "flagged": flagged,
        "n_features": len(features),
        "n_train": int(X_train.shape[0]),
        "rmse": rmse(xgb_pred, truth),
        "r2": r2(xgb_pred, truth),
        "within10": float(np.mean(error <= 10)),
        "within20": float(np.mean(error <= 20)),
        "baselines": baselines,
        "anomaly": [precision_recall(flagged, truth, t) for t in (20, 30)],
    }


def plot(result: dict, out: Path) -> None:
    truth, pred = result["truth"], result["pred"]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
    ax.scatter(truth, pred, s=22, alpha=0.75, color="#0b5cad")
    lim = [0, max(truth.max(), pred.max()) + 5]
    ax.plot(lim, lim, color="#59636e", lw=1, label="perfect prediction")
    ax.fill_between(
        lim,
        [v - 20 for v in lim],
        [v + 20 for v in lim],
        color="#0b5cad",
        alpha=0.08,
        label="within ±20 cycles",
    )
    ax.set(
        xlim=lim,
        ylim=lim,
        xlabel="Actual RUL (cycles)",
        ylabel="Predicted RUL (cycles)",
        title="Predicted vs actual RUL, 100 test engines",
    )
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "predicted_vs_actual.png")
    plt.close(fig)


def page(r: dict) -> str:
    e = html.escape
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    best_linear = r["baselines"]["Linear regression, same 55 features"][0]
    metrics = [
        (f"{r['rmse']:.2f}", "RMSE in cycles, 100 held-out test engines"),
        (f"{r['within20']:.0%}", "predictions within ±20 cycles"),
        (f"{r['r2']:.2f}", "R²"),
        (
            f"{1 - r['rmse'] / best_linear:.1%}",
            f"lower RMSE than linear regression ({best_linear:.1f})",
        ),
    ]
    baselines = "".join(
        f"<tr><td>{e(n)}</td><td>{v[0]:.2f}</td><td>{v[1]:.2f}</td></tr>"
        for n, v in r["baselines"].items()
    )
    anomaly = "".join(
        f"<tr><td>RUL &lt; {a['threshold']} cycles</td><td>{a['positives']}</td><td>{a['flagged']}</td>"
        f"<td>{a['tp']}</td><td>{a['precision']:.0%}</td><td>{a['recall']:.0%}</td></tr>"
        for a in r["anomaly"]
    )
    order = np.argsort(r["pred"])
    fleet = "".join(
        f'<tr class="{status(r["pred"][i]).lower()}"><td>{i + 1}</td><td>{r["pred"][i]:.0f}</td>'
        f'<td>{r["truth"][i]:.0f}</td><td>{int(round(r["pred"][i] - r["truth"][i])):+d}</td>'
        f'<td>{status(r["pred"][i])}</td><td>{"yes" if r["flagged"][i] else ""}</td></tr>'
        for i in order
    )
    counts = {s: sum(status(p) == s for p in r["pred"]) for s in ("CRITICAL", "MONITOR", "HEALTHY")}
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TurboPHM: turbofan RUL prediction report</title>
<meta name="description" content="Remaining useful life prediction for 100 NASA C-MAPSS turbofan engines: XGBoost, baselines, anomaly detection.">
<style>
:root{{--bg:#fff;--fg:#1b1f24;--muted:#59636e;--card:#f6f8fa;--line:#d1d9e0;--accent:#0b5cad;--crit:#cf222e;--warn:#9a6700;--ok:#1a7f37}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--card:#151b23;--line:#30363d;--accent:#4493f8;--crit:#f85149;--warn:#d29922;--ok:#3fb950}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:32px 20px 64px}}h1{{font-size:30px;margin:0 0 8px}}h2{{margin:44px 0 12px;font-size:22px}}
a{{color:var(--accent)}}.lead{{font-size:18px;color:var(--muted);margin:0 0 18px}}
.buttons a{{display:inline-block;margin:0 8px 8px 0;padding:8px 14px;border:1px solid var(--line);border-radius:6px;text-decoration:none;font-weight:600}}
.buttons a.primary{{background:var(--accent);color:#fff;border-color:var(--accent)}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:22px 0}}
.metric{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px}}.metric b{{display:block;font-size:26px}}.metric span{{color:var(--muted);font-size:14px}}
.note{{border-left:4px solid var(--accent);background:var(--card);padding:10px 14px;border-radius:4px;font-size:14px;color:var(--muted)}}
table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left}}th{{color:var(--muted);font-weight:600}}
tr.critical td:nth-child(5){{color:var(--crit);font-weight:700}}tr.monitor td:nth-child(5){{color:var(--warn);font-weight:700}}tr.healthy td:nth-child(5){{color:var(--ok)}}
.scroll{{max-height:520px;overflow-y:auto;border:1px solid var(--line);border-radius:8px}}.scroll th{{position:sticky;top:0;background:var(--card)}}
img{{max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}}
footer{{margin-top:48px;color:var(--muted);font-size:14px}}
</style></head><body><main>
<h1>TurboPHM: remaining useful life of turbofan engines</h1>
<p class="lead">Predicts how many cycles each engine has left before failure, from 21 sensors of the
NASA C-MAPSS FD001 simulation, and flags engines whose sensor patterns look abnormal.</p>
<div class="buttons"><a class="primary" href="{REPO_URL}">Code on GitHub</a>
<a href="{DASHBOARD_URL}">Interactive dashboard</a><a href="#fleet">Fleet table</a></div>
<div class="metrics">{"".join(f'<div class="metric"><b>{e(v)}</b><span>{e(k)}</span></div>' for v, k in metrics)}</div>
<p class="note">Built on {built} from commit <a href="{REPO_URL}/commit/{e(sha)}"><code>{e(sha)}</code></a>:
the models are retrained on the committed data and every number below comes from that run
(<code>report/build_report.py</code>). The interactive dashboard runs on a free host and can
take about a minute to wake up.</p>

<h2>Model vs baselines</h2>
<p>Last cycle of each of the 100 test engines, against NASA's ground-truth RUL. Training: {r['n_train']:,} cycles
from 100 run-to-failure engines, {r['n_features']} features (11 informative sensors, rolling means and standard deviations).</p>
<table><tr><th>Model</th><th>RMSE (cycles)</th><th>R²</th></tr>{baselines}</table>
<p>{r['within10']:.0%} of predictions are within ±10 cycles and {r['within20']:.0%} within ±20.</p>
<img src="predicted_vs_actual.png" alt="Scatter plot of predicted against actual RUL for 100 test engines" width="780">

<h2>Anomaly detection (Isolation Forest)</h2>
<p>Unsupervised, trained without RUL labels; an engine counts as flagged when its last cycle is anomalous.
Evaluated against engines that truly fail soon, at two thresholds:</p>
<table><tr><th>"Failing soon" means</th><th>Engines</th><th>Flagged</th><th>Correct</th><th>Precision</th><th>Recall</th></tr>{anomaly}</table>

<h2 id="fleet">Fleet table</h2>
<p>All 100 test engines, most urgent first: {counts['CRITICAL']} critical (predicted RUL under 20 cycles),
{counts['MONITOR']} to monitor (20 to 50), {counts['HEALTHY']} healthy.</p>
<div class="scroll"><table><tr><th>Engine</th><th>Predicted RUL</th><th>Actual RUL</th><th>Error</th><th>Status</th><th>Anomaly</th></tr>{fleet}</table></div>

<h2>Limitations</h2><ul>
<li>FD001 only: one operating condition and one fault mode. The other C-MAPSS subsets (six conditions, two fault modes) are harder.</li>
<li>Simulated data, 100 test engines: a different split or subset would move these numbers.</li>
<li>Linear regression on the same features is close (see table): most of the signal comes from the feature engineering. Published deep-learning models (CNN, LSTM) report lower RMSE on FD001.</li>
<li>Anomaly results rest on few positive engines, so precision and recall move a lot with the threshold.</li></ul>
<footer>Built by Rayhane Nouri · <a href="https://www.linkedin.com/in/rayhane-nouri-engineer/">LinkedIn</a> ·
<a href="{REPO_URL}">GitHub</a> · Data: NASA Prognostics Center of Excellence, C-MAPSS</footer>
</main></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="_site")
    out = ROOT / parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    result = run()
    plot(result, out)
    (out / "index.html").write_text(page(result))
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
