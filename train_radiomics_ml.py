"""
Training, Validasi, Komparasi, dan Interpretabilitas Model ML Radiomics (Hemispheric Asymmetry)
untuk Prediksi Keterlibatan 10 Regio ASPECTS & Skor Auto-ASPECTS Objektif (0-10).

Mengikuti prinsip ML Best Practices:
- Strict Patient-Level Split (train=92, val=10, test=10 studi) SEBELUM fitting preprocessing.
- 5-Fold Patient GroupKFold CV di set train + kalibrasi threshold probabilitas di set val.
- Komparasi Naive Baseline, Rule-Based HU Baseline, Logistic Regression, RBF-SVM,
  Random Forest, Gradient Boosting (HistGBDT), dan MLP (+ XGBoost jika tersedia).
- Evaluasi berlapis: ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, Bootstrap 95% CI,
  MAE Skor ASPECTS (0-10), Akurasi Triage Klinis (ASPECTS >= 6 vs < 6), Quadratic Cohen's Kappa,
  Slice-based Error Analysis (per Scanner & Level BGL/SGL), serta Feature Importance.
"""

import json
from pathlib import Path
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "processed_aspects"
MODEL_DIR = OUT_DIR / "models"
PLOT_DIR = OUT_DIR / "ml_plots"

# Threshold ground truth klinis: >= 10% volume regio pada slab BGL/SGL mengalami infark core CTP
CORE_OVERLAP_THRESHOLD = 0.10


def enrich_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan fitur interaksi asimetri yang bermakna secara klinis tanpa kebocoran data."""
    out = df.copy()
    out["age_num"] = pd.to_numeric(out["age"], errors="coerce")
    out["age_missing"] = out["age_num"].isna().astype(int)
    out["sex_clean"] = out["sex"].fillna("unknown").astype(str)

    # Normalisasi z-score asimetri lokal terhadap standar deviasi HU regio tersebut
    out["asym_zscore"] = out["asym_slab_hu_diff"] / (out["hu_std"] + 1.0)
    # Deviasi HU regio relatif terhadap rata-rata hemisfernya sendiri (mendeteksi lesi fokal)
    hemi_means = out.groupby(["study_uid", "hemisphere"])["slab_hu_mean"].transform("mean")
    hemi_stds = out.groupby(["study_uid", "hemisphere"])["slab_hu_mean"].transform("std").fillna(1.0)
    out["within_hemi_hu_diff"] = out["slab_hu_mean"] - hemi_means
    out["within_hemi_hu_z"] = out["within_hemi_hu_diff"] / (hemi_stds + 0.5)

    # Rata-rata asimetri tetangga satu level (BGL atau SGL) di hemisfer yang sama (konteks teritori MCA)
    lvl_asym = out.groupby(["study_uid", "hemisphere", "level"])["asym_slab_hu_diff"].transform("mean")
    out["level_hemi_asym_mean"] = lvl_asym
    lvl_hypo = out.groupby(["study_uid", "hemisphere", "level"])["asym_hypo30_diff"].transform("mean")
    out["level_hemi_hypo30_mean"] = lvl_hypo

    return out


NUMERIC_FEATURES = [
    "age_num",
    "age_missing",
    "roi_pixels",
    "hu_mean",
    "hu_std",
    "hu_p10",
    "hu_p25",
    "hu_median",
    "hu_p75",
    "hu_p90",
    "hu_iqr",
    "hu_skew",
    "hu_kurt",
    "hypo_22",
    "hypo_26",
    "hypo_30",
    "hypo_34",
    "slab_hu_mean",
    "slab_hu_p25",
    "grad_mean",
    "local_std_mean",
    "asym_hu_diff",
    "asym_hu_ratio",
    "asym_slab_hu_diff",
    "asym_slab_p25_diff",
    "asym_median_diff",
    "asym_p25_diff",
    "asym_p10_diff",
    "asym_std_diff",
    "asym_hypo26_diff",
    "asym_hypo30_diff",
    "asym_hypo34_diff",
    "asym_grad_diff",
    "asym_lstd_diff",
    "hemi_global_hu_diff",
    "asym_zscore",
    "within_hemi_hu_diff",
    "within_hemi_hu_z",
    "level_hemi_asym_mean",
    "level_hemi_hypo30_mean",
]

ORDINAL_FEATURES = ["age_group"]
NOMINAL_FEATURES = ["level", "region_name", "sex_clean"]


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ord_pipe = Pipeline(
        [
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[["10_29", "30_49", "50_69", "70_89"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        ]
    )
    nom_pipe = Pipeline(
        [
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("ord", ord_pipe, ORDINAL_FEATURES),
            ("nom", nom_pipe, NOMINAL_FEATURES),
        ]
    )


def get_candidate_models() -> dict[str, Pipeline]:
    models = {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "RBF SVM": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", SVC(C=1.2, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=7,
                        min_samples_leaf=8,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        max_depth=4,
                        learning_rate=0.04,
                        min_samples_leaf=15,
                        l2_regularization=2.0,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "MLP Neural Net": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=1.5,
                        max_iter=400,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBoost"] = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=3,
                        learning_rate=0.04,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=3.0,
                        scale_pos_weight=6.0,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    except ImportError:
        pass

    return models


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mencari threshold probabilitas yang memaksimalkan F1-Score tanpa bias ekstrem."""
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.15, 0.85, 71):
        f1 = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def compute_aspects_patient_metrics(df_split: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Menghitung skor ASPECTS (0-10) per hemisfer & per pasien (hemisfer terdampak / skor terendah):
    ASPECTS = 10 - jumlah regio iskemik pada hemisfer tersebut.
    """
    tmp = df_split[["study_uid", "hemisphere", "region_id"]].copy()
    tmp["y_true"] = y_true
    tmp["y_pred"] = y_pred

    # Skor ASPECTS per hemisfer (20 hemisfer untuk 10 pasien)
    hemi_grp = tmp.groupby(["study_uid", "hemisphere"])
    hemi_true = 10 - hemi_grp["y_true"].sum().values
    hemi_pred = 10 - hemi_grp["y_pred"].sum().values

    # Skor ASPECTS klinis pasien = minimum dari hemisfer Kanan & Kiri (sisi stroke aktif)
    pat_df = (
        tmp.groupby(["study_uid", "hemisphere"])[["y_true", "y_pred"]]
        .sum()
        .reset_index()
    )
    pat_df["aspects_true"] = 10 - pat_df["y_true"]
    pat_df["aspects_pred"] = 10 - pat_df["y_pred"]
    pat_min = pat_df.groupby("study_uid")[["aspects_true", "aspects_pred"]].min()

    p_true = pat_min["aspects_true"].values
    p_pred = pat_min["aspects_pred"].values

    hemi_mae = float(mean_absolute_error(hemi_true, hemi_pred))
    hemi_rmse = float(np.sqrt(mean_squared_error(hemi_true, hemi_pred)))
    pat_mae = float(mean_absolute_error(p_true, p_pred))
    pat_within_1 = float(np.mean(np.abs(p_true - p_pred) <= 1))
    hemi_within_1 = float(np.mean(np.abs(hemi_true - hemi_pred) <= 1))

    # Triage klinis trombektomi AHA/ASA: ASPECTS >= 6 vs < 6
    triage_acc = float(np.mean((hemi_true >= 6) == (hemi_pred >= 6)))

    if len(np.unique(hemi_true)) > 1 and len(np.unique(hemi_pred)) > 1:
        qwk = float(cohen_kappa_score(hemi_true, hemi_pred, weights="quadratic"))
    else:
        qwk = 0.0

    return {
        "hemisphere_aspects_mae": round(hemi_mae, 4),
        "hemisphere_aspects_rmse": round(hemi_rmse, 4),
        "hemisphere_within_1pt": round(hemi_within_1, 4),
        "patient_aspects_mae": round(pat_mae, 4),
        "patient_within_1pt": round(pat_within_1, 4),
        "triage_aspects_ge6_acc": round(triage_acc, 4),
        "quadratic_cohen_kappa": round(qwk, 4),
    }


def evaluate_predictions(
    df_split: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0
    f1 = float(f1_score(y_true, preds, zero_division=0))
    sens = float(tp / (tp + fn + 1e-8))
    spec = float(tn / (tn + fp + 1e-8))

    res = {
        "threshold": round(threshold, 3),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    res.update(compute_aspects_patient_metrics(df_split, y_true, preds))
    return res


def bootstrap_ci_95(y_true: np.ndarray, probs: np.ndarray, threshold: float, n_boot: int = 1000) -> dict:
    """Menghitung 95% Confidence Interval via bootstrapping untuk ROC-AUC dan F1."""
    rng = np.random.default_rng(42)
    aucs, f1s = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = probs[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        f1s.append(f1_score(yt, (yp >= threshold).astype(int), zero_division=0))
    return {
        "roc_auc_95ci": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "f1_95ci": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }


def run_target_experiment(df: pd.DataFrame, target_col: str, target_thr: float, tag: str) -> dict:
    print(f"\n{'='*72}")
    print(f"EKSPERIMEN RADIOMICS ML: {tag} ({target_col} >= {target_thr})")
    print(f"{'='*72}")

    df = df.copy()
    df["target"] = (df[target_col] >= target_thr).astype(int)

    train_df = df[df["part"] == "train"].reset_index(drop=True)
    val_df = df[df["part"] == "val"].reset_index(drop=True)
    test_df = df[df["part"] == "test"].reset_index(drop=True)

    y_train = train_df["target"].values
    y_val = val_df["target"].values
    y_test = test_df["target"].values

    print(
        f"Positif rate -> Train: {y_train.mean():.3f} ({y_train.sum()}/{len(y_train)}) | "
        f"Val: {y_val.mean():.3f} ({y_val.sum()}/{len(y_val)}) | "
        f"Test: {y_test.mean():.3f} ({y_test.sum()}/{len(y_test)})"
    )

    all_cols = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES
    X_train = train_df[all_cols]
    X_val = val_df[all_cols]
    X_test = test_df[all_cols]

    results = {}

    # 1. Naive Baseline (selalu prediksi mayoritas = normal / ASPECTS 10)
    naive_probs_val = np.zeros_like(y_val, dtype=float)
    naive_probs_test = np.zeros_like(y_test, dtype=float)
    results["Naive Baseline (Majority)"] = {
        "cv_train": evaluate_predictions(train_df, y_train, np.zeros_like(y_train, dtype=float), 0.5),
        "val": evaluate_predictions(val_df, y_val, naive_probs_val, 0.5),
        "test": evaluate_predictions(test_df, y_test, naive_probs_test, 0.5),
    }

    # 2. Rule-Based Radiological HU Asymmetry Baseline (-asym_slab_hu_diff)
    rule_score_train = 1.0 / (1.0 + np.exp(train_df["asym_slab_hu_diff"].values + 2.0))
    rule_score_val = 1.0 / (1.0 + np.exp(val_df["asym_slab_hu_diff"].values + 2.0))
    rule_score_test = 1.0 / (1.0 + np.exp(test_df["asym_slab_hu_diff"].values + 2.0))
    rule_thr = find_best_threshold(y_train, rule_score_train)
    results["Rule-Based HU Asymmetry"] = {
        "cv_train": evaluate_predictions(train_df, y_train, rule_score_train, rule_thr),
        "val": evaluate_predictions(val_df, y_val, rule_score_val, rule_thr),
        "test": evaluate_predictions(test_df, y_test, rule_score_test, rule_thr),
    }

    # 3. Model-model ML dengan 5-Fold Patient GroupKFold CV di Train
    gkf = GroupKFold(n_splits=5)
    models = get_candidate_models()
    fitted_models = {}
    test_curves = {}

    best_model_name = None
    best_selection_score = -1.0

    for name, pipe in models.items():
        # Out-of-fold patient-level CV predictions di train (untuk pemilihan threshold & evaluasi bebas bocor)
        oof_probs = cross_val_predict(
            pipe, X_train, y_train, groups=train_df["study_uid"], cv=gkf, method="predict_proba", n_jobs=-1
        )[:, 1]

        # Fit pada seluruh train set
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        test_probs = pipe.predict_proba(X_test)[:, 1]

        # Kalibrasi threshold pada kombinasi OOF-Train + Val (tanpa menyentuh Test!)
        cal_y = np.concatenate([y_train, y_val])
        cal_p = np.concatenate([oof_probs, val_probs])
        thr = find_best_threshold(cal_y, cal_p)

        cv_metrics = evaluate_predictions(train_df, y_train, oof_probs, thr)
        val_metrics = evaluate_predictions(val_df, y_val, val_probs, thr)
        test_metrics = evaluate_predictions(test_df, y_test, test_probs, thr)
        test_metrics.update(bootstrap_ci_95(y_test, test_probs, thr))

        # Skor seleksi model berbasis OOF-CV & Validation (bukan Test!)
        sel_score = 0.5 * (cv_metrics["roc_auc"] + cv_metrics["f1"]) + 0.5 * (
            val_metrics["roc_auc"] + val_metrics["f1"]
        )
        if sel_score > best_selection_score:
            best_selection_score = sel_score
            best_model_name = name

        results[name] = {
            "cv_train": cv_metrics,
            "val": val_metrics,
            "test": test_metrics,
        }
        fitted_models[name] = (pipe, thr, val_probs, test_probs, oof_probs)
        test_curves[name] = (y_test, test_probs)

        print(
            f"{name:24s} | CV AUC={cv_metrics['roc_auc']:.3f} F1={cv_metrics['f1']:.3f} | "
            f"Val AUC={val_metrics['roc_auc']:.3f} F1={val_metrics['f1']:.3f} MAE={val_metrics['hemisphere_aspects_mae']:.2f} | "
            f"Test AUC={test_metrics['roc_auc']:.3f} F1={test_metrics['f1']:.3f} "
            f"MAE={test_metrics['hemisphere_aspects_mae']:.2f} Kappa={test_metrics['quadratic_cohen_kappa']:.3f}"
        )

    assert best_model_name is not None
    print(f"\n>>> Model Terbaik (berdasarkan Patient-CV & Val): {best_model_name}")
    best_pipe, best_thr, best_val_p, best_test_p, best_oof_p = fitted_models[best_model_name]

    # Slice-based error analysis pada gabungan Val + Test (400 regio, 20 pasien)
    eval_df = pd.concat([val_df, test_df], ignore_index=True)
    eval_y = np.concatenate([y_val, y_test])
    eval_p = np.concatenate([best_val_p, best_test_p])

    slice_analysis = {"by_manufacturer": {}, "by_level": {}}
    for mfg, g in eval_df.groupby("manufacturer"):
        idx = g.index.values
        if len(np.unique(eval_y[idx])) > 1:
            slice_analysis["by_manufacturer"][str(mfg)] = evaluate_predictions(
                g, eval_y[idx], eval_p[idx], best_thr
            )
    for lvl, g in eval_df.groupby("level"):
        idx = g.index.values
        if len(np.unique(eval_y[idx])) > 1:
            slice_analysis["by_level"][str(lvl)] = evaluate_predictions(
                g, eval_y[idx], eval_p[idx], best_thr
            )

    # Interpretabilitas: Permutation Feature Importance pada Validation + Test
    perm = permutation_importance(
        best_pipe,
        eval_df[all_cols],
        eval_y,
        scoring="roc_auc",
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
    )
    imp_order = np.argsort(perm.importances_mean)[::-1][:15]
    top_features = [
        {
            "feature": all_cols[i],
            "importance_mean": round(float(perm.importances_mean[i]), 5),
            "importance_std": round(float(perm.importances_std[i]), 5),
        }
        for i in imp_order
    ]

    # Simpan model terbaik + metadata
    with open(MODEL_DIR / f"radiomics_{tag}_best.pkl", "wb") as f:
        pickle.dump(
            {
                "model_name": best_model_name,
                "pipeline": best_pipe,
                "threshold": best_thr,
                "features": all_cols,
                "numeric_features": NUMERIC_FEATURES,
                "ordinal_features": ORDINAL_FEATURES,
                "nominal_features": NOMINAL_FEATURES,
                "target_col": target_col,
                "target_thr": target_thr,
            },
            f,
        )

    # Simpan prediksi per regio untuk seluruh 2.240 baris (OOF di train, prediksi murni di val/test)
    pred_df = df[["study_uid", "part", "hemisphere", "level", "region_id", "region_name", target_col]].copy()
    pred_df["gt_ischemic"] = df["target"]
    prob_map = np.zeros(len(df), dtype=float)
    prob_map[df["part"] == "train"] = best_oof_p
    prob_map[df["part"] == "val"] = best_val_p
    prob_map[df["part"] == "test"] = best_test_p
    pred_df["radiomics_prob"] = np.round(prob_map, 4)
    pred_df["radiomics_pred"] = (prob_map >= best_thr).astype(int)
    pred_df.to_csv(OUT_DIR / f"radiomics_predictions_{tag}.csv", index=False)

    # Plot ROC, PR, Feature Importance, & ASPECTS Actual vs Predicted
    _save_diagnostic_plots(tag, test_curves, top_features, eval_df, eval_y, eval_p, best_thr, best_model_name)

    return {
        "tag": tag,
        "target_definition": f"{target_col} >= {target_thr}",
        "best_model": best_model_name,
        "models": results,
        "slice_analysis_val_test": slice_analysis,
        "top_features": top_features,
    }


def _save_diagnostic_plots(
    tag: str,
    test_curves: dict,
    top_features: list[dict],
    eval_df: pd.DataFrame,
    eval_y: np.ndarray,
    eval_p: np.ndarray,
    best_thr: float,
    best_model_name: str,
):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Panel 1: ROC Curves (Test Set)
    for name, (yt, yp) in test_curves.items():
        fpr, tpr, _ = roc_curve(yt, yp)
        auc_v = roc_auc_score(yt, yp)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc_v:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title(f"Test ROC Curves ({tag})")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.25)

    # Panel 2: Top 12 Permutation Feature Importances
    top12 = top_features[:12][::-1]
    axes[1].barh(
        [x["feature"] for x in top12],
        [x["importance_mean"] for x in top12],
        xerr=[x["importance_std"] for x in top12],
        color="#1f77b4",
        alpha=0.85,
    )
    axes[1].set_title(f"Top Radiomics Features ({best_model_name})")
    axes[1].set_xlabel("ROC-AUC Permutation Importance")
    axes[1].grid(alpha=0.25, axis="x")

    # Panel 3: Hemisphere ASPECTS Score Actual vs Predicted (Val + Test)
    tmp = eval_df[["study_uid", "hemisphere"]].copy()
    tmp["yt"] = eval_y
    tmp["yp"] = (eval_p >= best_thr).astype(int)
    h_scores = tmp.groupby(["study_uid", "hemisphere"])[["yt", "yp"]].sum()
    true_asp = 10 - h_scores["yt"].values
    pred_asp = 10 - h_scores["yp"].values
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(true_asp))
    axes[2].scatter(true_asp + jitter, pred_asp + jitter, alpha=0.75, c="#d62728", edgecolors="k")
    axes[2].plot([0, 10], [0, 10], "k--", alpha=0.5, label="Ideal (y=x)")
    axes[2].set_xlim(-0.5, 10.5)
    axes[2].set_ylim(-0.5, 10.5)
    axes[2].set_title(f"Auto-ASPECTS vs CTP Ground Truth (Val+Test)")
    axes[2].set_xlabel("Ground Truth CTP ASPECTS (0-10)")
    axes[2].set_ylabel("Predicted Auto-ASPECTS (0-10)")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"radiomics_diagnostics_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(OUT_DIR / "aspects_radiomics_dataset.csv")
    df = enrich_engineered_features(raw_df)

    # Eksperimen Utama 1: Ischemic Core ASPECTS (core_slab_frac >= 0.10) - Standar klinis kerusakan ireversibel
    core_report = run_target_experiment(df, "core_slab_frac", CORE_OVERLAP_THRESHOLD, "core")

    # Eksperimen Pendamping 2: Total Ischemic Territory ASPECTS (lesion_slab_frac >= 0.15) - Core + Penumbra
    lesion_report = run_target_experiment(df, "lesion_slab_frac", 0.15, "total_ischemia")

    full_report = {
        "primary_core_aspects": core_report,
        "secondary_total_ischemia_aspects": lesion_report,
    }
    report_path = OUT_DIR / "radiomics_ml_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nLaporan lengkap Radiomics ML disimpan ke: {report_path}")


if __name__ == "__main__":
    main()
