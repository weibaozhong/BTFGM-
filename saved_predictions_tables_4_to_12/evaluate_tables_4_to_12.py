#!/usr/bin/env python3
import csv
import zipfile
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent

TABLES = [
    ("Table 4",  "Table04_DKASC_Multivariate", ["BTFGM", "TimeKAN", "S_Mamba", "Hybrid_CNN_Transformer", "DWT_Former", "iTransformer", "PatchTST", "FEDformer", "Informer"]),
    ("Table 5",  "Table05_YSS_Multivariate",   ["BTFGM", "TimeKAN", "S_Mamba", "Hybrid_CNN_Transformer", "DWT_Former", "iTransformer", "PatchTST", "FEDformer", "Informer"]),
    ("Table 6",  "Table06_HK_Multivariate",    ["BTFGM", "TimeKAN", "S_Mamba", "Hybrid_CNN_Transformer", "DWT_Former", "iTransformer", "PatchTST", "FEDformer", "Informer"]),
    ("Table 7",  "Table07_DKASC_Univariate",   ["BTFGM", "TimeKAN", "S_Mamba", "Hybrid_CNN_Transformer", "DWT_Former", "iTransformer", "PatchTST", "FEDformer", "Informer"]),
    ("Table 8",  "Table08_YSS_Univariate",     ["BTFGM", "TimeKAN", "S_Mamba", "Hybrid_CNN_Transformer", "DWT_Former", "iTransformer", "PatchTST", "FEDformer", "Informer"]),
    ("Table 9",  "Table09_HK_Univariate",      ["BTFGM", "TimeKAN", "S_Mamba", "Hybrid_CNN_Transformer", "DWT_Former", "iTransformer", "PatchTST", "FEDformer", "Informer"]),
    ("Table 10", "Table10_DKASC_Ablation",     ["BTFGM", "Not-BIM", "Not-BTGM", "Not-BFGM", "NoDWT", "ConcatCM", "NoDWT-ConcatCM"]),
    ("Table 11", "Table11_YSS_Ablation",       ["BTFGM", "Not-BIM", "Not-BTGM", "Not-BFGM", "NoDWT", "ConcatCM", "NoDWT-ConcatCM"]),
    ("Table 12", "Table12_HK_Ablation",        ["BTFGM", "Not-BIM", "Not-BTGM", "Not-BFGM", "NoDWT", "ConcatCM", "NoDWT-ConcatCM"]),
]


def MSE(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((true - pred) ** 2))


def MAE(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(true - pred)))


def RMSE(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def RSE(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - np.mean(true)) ** 2)))


def R2(pred: np.ndarray, true: np.ndarray) -> float:
    return float(1.0 - np.sum((true - pred) ** 2) / np.sum((true - np.mean(true)) ** 2))


def main():
    if any(not (BASE / folder / h / "true.npy").exists() for _, folder, _ in TABLES for h in ("T+4", "T+8", "T+14", "T+30")):
        for zf in sorted(BASE.glob("*.zip")):
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(BASE)

    rows = []
    for table_name, folder, models in TABLES:
        for horizon in ("T+4", "T+8", "T+14", "T+30"):
            h_dir = BASE / folder / horizon
            true = np.load(str(h_dir / "true.npy")).astype(np.float64)
            for model in models:
                pred = np.load(str(h_dir / f"{model}_pred.npy")).astype(np.float64)
                mse = MSE(pred, true)
                mae = MAE(pred, true)
                rmse = RMSE(pred, true)
                rse = RSE(pred, true)
                r2 = R2(pred, true)
                rows.append({
                    "Table": table_name,
                    "Horizon": horizon,
                    "Model": model,
                    "MSE": f"{mse:.3f}",
                    "MAE": f"{mae:.3f}",
                    "RMSE": f"{rmse:.3f}",
                    "RSE": f"{rse:.3f}",
                    "R2": f"{r2:.3f}",
                })

    out_csv = BASE / "evaluated_metrics_tables_4_to_12.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Table", "Horizon", "Model", "MSE", "MAE", "RMSE", "RSE", "R2"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} evaluated rows to {out_csv}")


if __name__ == "__main__":
    main()
