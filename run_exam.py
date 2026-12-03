from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from features import FEATURE_COLUMNS, compute_features
from labeling import LABEL_MAP, create_trend_labels

HORIZON_CFG = {
    1: {"atr_mult": 0.5, "min_threshold": 0.005},
    5: {"atr_mult": 1.0, "min_threshold": 0.010},
}


def load_stock_csv(csv_path: Path, symbol: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"]).copy()
    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    df["Symbol"] = symbol
    return df


def evaluate_exam_csv(exam_csv: Path, model_path: Path, horizon: int) -> None:
    """Run trained LightGBM model against an unseen exam CSV containing features & ground-truth labels."""
    df = pd.read_csv(exam_csv)
    target_col = f"target_{horizon}d"
    ret_col = f"fwd_ret_{horizon}d"

    booster = lgb.Booster(model_file=str(model_path))
    proba = booster.predict(df[FEATURE_COLUMNS])
    preds = np.argmax(proba, axis=1)
    y_true = df[target_col].astype(int).to_numpy()

    acc = accuracy_score(y_true, preds)
    bal = balanced_accuracy_score(y_true, preds)
    mf1 = f1_score(y_true, preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])

    print(f"\n================ EXAM TEST ({horizon}D Trend) ================")
    print(f"Exam file : {exam_csv.name} ({len(df)} unseen rows, {df['Date'].min()} .. {df['Date'].max()})")
    print(f"Model     : {model_path.name}")
    print(f"Accuracy  : {acc:.4f} | Balanced Acc: {bal:.4f} | Macro F1: {mf1:.4f}")
    print("\nConfusion Matrix (rows=Actual [Down, Sideways, Up], cols=Predicted):")
    print(pd.DataFrame(cm, index=["Act_Down", "Act_Side", "Act_Up"], columns=["Pred_Down", "Pred_Side", "Pred_Up"]))
    print("\nClassification Report:")
    print(classification_report(y_true, preds, target_names=["Down", "Sideways", "Up"], zero_division=0))

    # High-confidence directional check
    up_mask = (proba[:, 2] >= 0.40) & (proba[:, 2] > proba[:, 0])
    dn_mask = (proba[:, 0] >= 0.40) & (proba[:, 0] > proba[:, 2])
    if up_mask.any():
        print(f"High-conf UP   (p>=0.40, n={up_mask.sum():4d}): avg actual {horizon}D return = {df.loc[up_mask, ret_col].mean()*100:+.3f}%")
    if dn_mask.any():
        print(f"High-conf DOWN (p>=0.40, n={dn_mask.sum():4d}): avg actual {horizon}D return = {df.loc[dn_mask, ret_col].mean()*100:+.3f}%")


def predict_single_stock(symbol: str, data_dir: Path, models_dir: Path) -> None:
    """Predict latest next-day (1D) and next-week (5D) trend directly from a raw stock CSV."""
    sym = symbol.upper()
    csv_path = data_dir / "daily_history" / f"{sym}.csv"
    if not csv_path.is_file():
        csv_path = data_dir / "daily_history" / f"{sym}_SET.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Stock CSV not found: {csv_path}")

    df = load_stock_csv(csv_path, symbol=symbol.upper())
    feat = compute_features(df).dropna(subset=FEATURE_COLUMNS)
    latest = feat.iloc[[-1]]
    latest_date = str(latest["Date"].iloc[0].date())
    latest_close = float(latest["Close"].iloc[0])

    print(f"\n=== Latest Trend Prediction for {symbol.upper()} (as of {latest_date}, Close={latest_close:.2f}) ===")
    for horizon in (1, 5):
        booster = lgb.Booster(model_file=str(models_dir / f"lgbm_trend_{horizon}d.txt"))
        p = booster.predict(latest[FEATURE_COLUMNS])[0]
        pred_cls = int(np.argmax(p))
        print(
            f"  {horizon}D Trend -> {LABEL_MAP[pred_cls]:8s} "
            f"(P_Down={p[0]:.3f}, P_Sideways={p[1]:.3f}, P_Up={p[2]:.3f})"
        )


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run Unseen Exam Evaluation or Predict a Single Stock")
    parser.add_argument("--symbol", default=None, help="Optional stock symbol (e.g. AOT, PTT) for latest prediction")
    args = parser.parse_args()

    data_dir = base / "data"
    models_dir = base / "models"

    if args.symbol:
        predict_single_stock(args.symbol, data_dir, models_dir)
    else:
        for horizon in (1, 5):
            evaluate_exam_csv(
                exam_csv=data_dir / f"exam_test_{horizon}d.csv",
                model_path=models_dir / f"lgbm_trend_{horizon}d.txt",
                horizon=horizon,
            )


if __name__ == "__main__":
    main()
