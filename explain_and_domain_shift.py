"""
Explainable AI (SHAP) & Analisis Scanner Domain Shift (SIEMENS vs GE, BGL vs SGL)
100% lokal & offline (tanpa API LLM).

Menghasilkan 3 grafik siap lampir untuk Bab 4 Laporan:
  1. processed_aspects/ml_plots/shap_summary_<target>.png
  2. processed_aspects/ml_plots/shap_waterfall_top_case_<target>.png
  3. processed_aspects/ml_plots/domain_shift_<target>.png

Jalankan di terminal:
    pip install shap
    python3 explain_and_domain_shift.py --target core
    python3 explain_and_domain_shift.py --target total_ischemia
"""

import argparse
import json
from pathlib import Path
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from train_radiomics_ml import enrich_engineered_features

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "processed_aspects"
MODEL_DIR = OUT_DIR / "models"
PLOT_DIR = OUT_DIR / "ml_plots"


def _clean_feature_names(raw_names: np.ndarray) -> list[str]:
    cleaned = []
    for n in raw_names:
        s = str(n)
        for prefix in ("num__", "ord__", "nom__"):
            if s.startswith(prefix):
                s = s[len(prefix) :]
        cleaned.append(s)
    return cleaned


def compute_shap_explanation(bundle: dict, df_train: pd.DataFrame, df_eval: pd.DataFrame, tag: str):
    pipe = bundle["pipeline"]
    cols = bundle["features"]
    model_name = bundle["model_name"]

    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    X_train_tr = prep.transform(df_train[cols])
    X_eval_tr = prep.transform(df_eval[cols])
    feat_names = _clean_feature_names(prep.get_feature_names_out())

    # Pilih Explainer SHAP yang optimal sesuai tipe model
    clf_cls = clf.__class__.__name__
    print(f"Menghitung nilai SHAP untuk model terbaik: {model_name} ({clf_cls})...")

    if clf_cls in ("LogisticRegression",):
        explainer = shap.LinearExplainer(clf, X_train_tr, feature_names=feat_names)
        shap_exp = explainer(X_eval_tr)
    elif clf_cls in ("RandomForestClassifier", "HistGradientBoostingClassifier", "XGBClassifier"):
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_eval_tr)
        if isinstance(sv, list):
            sv_pos = sv[1]
            base_val = explainer.expected_value[1]
        elif sv.ndim == 3:
            sv_pos = sv[:, :, 1]
            base_val = explainer.expected_value[1]
        else:
            sv_pos = sv
            base_val = explainer.expected_value
        shap_exp = shap.Explanation(
            values=sv_pos,
            base_values=np.full(len(X_eval_tr), float(np.mean(base_val))),
            data=X_eval_tr,
            feature_names=feat_names,
        )
    else:
        bg = shap.kmeans(X_train_tr, 30)
        explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg)
        sv_pos = explainer.shap_values(X_eval_tr[:120], nsamples=100)
        shap_exp = shap.Explanation(
            values=sv_pos,
            base_values=np.full(len(sv_pos), float(explainer.expected_value)),
            data=X_eval_tr[:120],
            feature_names=feat_names,
        )

    # 1. SHAP Summary (Beeswarm) Plot
    plt.figure(figsize=(10, 6.5))
    shap.plots.beeswarm(shap_exp, max_display=15, show=False)
    plt.title(f"SHAP Feature Impact — {model_name} ({tag})", fontsize=12, pad=12)
    plt.tight_layout()
    sum_path = PLOT_DIR / f"shap_summary_{tag}.png"
    plt.savefig(sum_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Tersimpan: {sum_path}")

    # 2. SHAP Waterfall Plot untuk 1 contoh kasus positif tertinggi (Explainable AI per pasien)
    probs = pipe.predict_proba(df_eval[cols])[:, 1]
    n_avail = len(shap_exp)
    top_idx = int(np.argmax(probs[:n_avail]))
    top_row = df_eval.iloc[top_idx]

    plt.figure(figsize=(10, 5.5))
    shap.plots.waterfall(shap_exp[top_idx], max_display=12, show=False)
    plt.title(
        f"SHAP Waterfall — {top_row['region_name']} (Sisi {top_row['hemisphere']}, "
        f"Prob={probs[top_idx]*100:.1f}%, ΔHU={top_row['asym_slab_hu_diff']:+.1f})",
        fontsize=10,
        pad=12,
    )
    plt.tight_layout()
    wf_path = PLOT_DIR / f"shap_waterfall_top_case_{tag}.png"
    plt.savefig(wf_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Tersimpan: {wf_path}")


def plot_domain_shift(report: dict, tag: str):
    key = "primary_core_aspects" if tag == "core" else "secondary_total_ischemia_aspects"
    sec = report[key]
    slice_info = sec["slice_analysis_val_test"]

    mfg_dict = slice_info.get("by_manufacturer", {})
    lvl_dict = slice_info.get("by_level", {})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Scanner Domain Shift (SIEMENS vs GE)
    if mfg_dict:
        mfgs = list(mfg_dict.keys())
        short_names = [m.replace(" MEDICAL SYSTEMS", "") for m in mfgs]
        aucs = [mfg_dict[m]["roc_auc"] for m in mfgs]
        f1s = [mfg_dict[m]["f1"] for m in mfgs]
        maes = [mfg_dict[m]["hemisphere_aspects_mae"] for m in mfgs]

        x = np.arange(len(mfgs))
        w = 0.28
        b1 = axes[0].bar(x - w / 2, aucs, width=w, label="ROC-AUC", color="#1f77b4")
        b2 = axes[0].bar(x + w / 2, f1s, width=w, label="F1-Score", color="#ff7f0e")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"{sn}\n(MAE={m:.2f})" for sn, m in zip(short_names, maes)])
        axes[0].set_ylim(0, 1.05)
        axes[0].set_ylabel("Skor Metrik")
        axes[0].set_title(f"Scanner Domain Shift (Val+Test, {tag})")
        axes[0].legend()
        axes[0].grid(alpha=0.25, axis="y")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=9)

    # Panel 2: Level Anatomi (BGL vs SGL)
    if lvl_dict:
        lvls = list(lvl_dict.keys())
        aucs = [lvl_dict[l]["roc_auc"] for l in lvls]
        f1s = [lvl_dict[l]["f1"] for l in lvls]
        sens = [lvl_dict[l]["sensitivity"] for l in lvls]

        x = np.arange(len(lvls))
        w = 0.25
        b1 = axes[1].bar(x - w, aucs, width=w, label="ROC-AUC", color="#1f77b4")
        b2 = axes[1].bar(x, f1s, width=w, label="F1-Score", color="#ff7f0e")
        b3 = axes[1].bar(x + w, sens, width=w, label="Sensitivity", color="#2ca02c")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"{l} ({'7 Regio' if l == 'BGL' else '3 Regio'})" for l in lvls])
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("Skor Metrik")
        axes[1].set_title(f"Performa per Level Anatomi (Val+Test, {tag})")
        axes[1].legend()
        axes[1].grid(alpha=0.25, axis="y")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    out_path = PLOT_DIR / f"domain_shift_{tag}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Tersimpan: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate grafik SHAP Explainable AI & Scanner Domain Shift")
    parser.add_argument("--target", choices=["core", "total_ischemia"], default="core")
    args = parser.parse_args()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"radiomics_{args.target}_best.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model {model_path} belum ditemukan. Jalankan train_radiomics_ml.py terlebih dahulu."
        )

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    raw_df = pd.read_csv(OUT_DIR / "aspects_radiomics_dataset.csv")
    df = enrich_engineered_features(raw_df)
    df_train = df[df["part"] == "train"].reset_index(drop=True)
    df_eval = df[df["part"].isin(["val", "test"])].reset_index(drop=True)

    compute_shap_explanation(bundle, df_train, df_eval, args.target)

    report_path = OUT_DIR / "radiomics_ml_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        plot_domain_shift(report, args.target)

    print("\nSelesai! Semua grafik SHAP & Domain Shift tersimpan di processed_aspects/ml_plots/")


if __name__ == "__main__":
    main()
