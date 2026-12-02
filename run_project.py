"""
Electricity Consumption Anomaly Detector
Topic 26 — reproducible project pipeline.
The bundled dataset is synthetic and clearly labelled; no real household data is claimed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "household_electricity_hourly_synthetic.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42

def features(frame):
    t = pd.to_datetime(frame["timestamp"])
    p = frame["power_kw"].to_numpy()
    rolling = pd.Series(p).rolling(24, min_periods=1).mean().to_numpy()
    return pd.DataFrame({
        "power_kw": p,
        "hour": t.dt.hour.to_numpy(),
        "day_of_week": t.dt.dayofweek.to_numpy(),
        "rolling_mean_24h": rolling,
        "deviation_from_24h_mean": np.abs(p - rolling)
    })

def score(y, pred):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1-score": f1_score(y, pred, zero_division=0)
    }

def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    split = int(len(df) * 0.80)
    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy().reset_index(drop=True)

    # Reproducible synthetic test anomalies: 2% high-consumption spikes.
    rng = np.random.default_rng(SEED)
    y = np.zeros(len(test), dtype=int)
    n_anomalies = max(1, int(0.02 * len(test)))
    positions = rng.choice(len(test), size=n_anomalies, replace=False)
    y[positions] = 1
    test.loc[positions, "power_kw"] = (
        test.loc[positions, "power_kw"].to_numpy()
        * rng.uniform(2.5, 4.0, n_anomalies) + 0.8
    )

    # Baseline: upper three-sigma statistical threshold from training data.
    threshold = train.power_kw.mean() + 3 * train.power_kw.std()
    pred_baseline = (test.power_kw.to_numpy() > threshold).astype(int)

    # Proposed: Random Forest trained on normal training data and simulated
    # high/low anomalies generated from training records only.
    rng_aug = np.random.default_rng(2026)
    n_aug = int(len(train) * 0.12)
    hi_idx = rng_aug.choice(len(train), size=n_aug, replace=False)
    lo_idx = rng_aug.choice(len(train), size=n_aug, replace=False)
    high = train.copy()
    high.loc[high.index[hi_idx], "power_kw"] = (
        high.iloc[hi_idx]["power_kw"].to_numpy()
        * rng_aug.uniform(2.0, 3.2, n_aug) + 0.5
    )
    low = train.copy()
    low.loc[low.index[lo_idx], "power_kw"] = rng_aug.uniform(0.01, 0.08, n_aug)

    X_train = pd.concat([features(train), features(high), features(low)], ignore_index=True)
    y_train = np.concatenate([
        np.zeros(len(train), dtype=int),
        np.ones(len(high), dtype=int),
        np.ones(len(low), dtype=int)
    ])
    model = RandomForestClassifier(
        n_estimators=250, max_depth=12, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
    )
    model.fit(X_train, y_train)
    pred_rf = model.predict(features(test)).astype(int)

    results = pd.DataFrame([
        {"Model": "Baseline — Z-score", **score(y, pred_baseline)},
        {"Model": "Proposed — Random Forest", **score(y, pred_rf)}
    ])
    results.to_csv(OUT / "model_comparison.csv", index=False)
    test["actual_injected_anomaly"] = y
    test["zscore_alert"] = pred_baseline
    test["random_forest_alert"] = pred_rf
    test.to_csv(OUT / "test_predictions.csv", index=False)

    # Figures
    plt.figure(figsize=(12, 4))
    plt.plot(df.timestamp.iloc[:336], df.power_kw.iloc[:336], lw=.8)
    plt.title("Synthetic household electricity consumption — first 14 days")
    plt.xlabel("Timestamp"); plt.ylabel("Power (kW)"); plt.tight_layout()
    plt.savefig(OUT / "01_consumption_overview.png", dpi=160); plt.close()

    view = min(336, len(test))
    plt.figure(figsize=(12, 4))
    plt.plot(test.timestamp.iloc[:view], test.power_kw.iloc[:view], label="Consumption", lw=.8)
    pos = np.flatnonzero(y[:view])
    if len(pos):
        plt.scatter(test.timestamp.iloc[pos], test.power_kw.iloc[pos], marker="x",
                    label="Injected anomalies")
    plt.title("Test period with injected anomalies — first 14 days")
    plt.xlabel("Timestamp"); plt.ylabel("Power (kW)"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "02_injected_anomalies.png", dpi=160); plt.close()

    ax = results.set_index("Model")[["Precision", "Recall", "F1-score"]].plot(
        kind="bar", ylim=(0, 1), figsize=(8, 4))
    ax.set_ylabel("Score"); ax.set_title("Baseline vs proposed model")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(OUT / "03_model_comparison.png", dpi=160); plt.close()

    cm = confusion_matrix(y, pred_rf)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm)
    ax.set_xticks([0, 1], labels=["Normal", "Anomaly"])
    ax.set_yticks([0, 1], labels=["Normal", "Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Random Forest confusion matrix")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    fig.tight_layout(); fig.savefig(OUT / "04_confusion_matrix.png", dpi=160); plt.close(fig)

    print(results.round(4).to_string(index=False))
    print("\\nRandom Forest classification report:")
    print(classification_report(y, pred_rf, zero_division=0))
    print("\\nImportant interpretation: labels are synthetic injected anomalies, not verified real faults.")
    print("Random Forest may produce false positives; see confusion matrix and limitations.")

if __name__ == "__main__":
    main()
