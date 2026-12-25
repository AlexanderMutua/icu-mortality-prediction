"""Compare models with and without columns that reveal the outcome."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold

from icu_mortality.data import TARGET, download, features, load
from icu_mortality.models import MODELS

UNITS = ("MICU", "SICU")  # the FICU has a single death, so it cannot be evaluated


def risk(model, X):
    if hasattr(model[-1], "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def evaluate(frame, units=UNITS, repeats=3, models=MODELS):
    """Repeated five-fold cross-validation, one row per model and fold."""
    rows = []
    for unit in units:
        patients = frame[frame["service_unit"] == unit].reset_index(drop=True)
        y = patients[TARGET].to_numpy()
        for kind in ("dissertation", "first_day"):
            X = features(patients, kind)
            folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0)
            for name, build in models.items():
                for fold, (train, test) in enumerate(folds.split(X, y)):
                    model = build(fold).fit(X.iloc[train], y[train])
                    scores, predicted = risk(model, X.iloc[test]), model.predict(X.iloc[test])
                    rows.append({
                        "unit": unit, "features": kind, "model": name, "fold": fold,
                        "auroc": roc_auc_score(y[test], scores),
                        "auprc": average_precision_score(y[test], scores),
                        "accuracy": accuracy_score(y[test], predicted),
                        "recall": recall_score(y[test], predicted, zero_division=0),
                        "precision": precision_score(y[test], predicted, zero_division=0),
                    })
                print(f"{unit} {kind}: {name} done", flush=True)
    return pd.DataFrame(rows)


def leakage_check(frame):
    """How often each outcome column takes its 'died' value, by ICU outcome."""
    died = pd.DataFrame({
        "died in hospital": frame["hosp_exp_flg"] == 1,
        "died within 28 days": frame["day_28_flg"] == 1,
        "recorded as a death (not censored)": frame["censor_flg"] == 0,
    })
    return died.groupby(frame[TARGET]).mean().T.rename(columns={0: "survived ICU", 1: "died in ICU"})


def plot(scores, path):
    fig, axes = plt.subplots(1, len(UNITS), figsize=(11, 4.2), sharey=True)
    names = list(MODELS)
    for ax, unit in zip(axes, UNITS):
        for offset, kind, colour, label in ((-0.19, "dissertation", "#BBBBBB", "All columns"),
                                            (0.19, "first_day", "#0072B2", "First-day columns only")):
            part = scores[(scores["unit"] == unit) & (scores["features"] == kind)]
            stats = part.groupby("model")["auroc"].agg(["mean", "std"]).loc[names]
            ax.bar(np.arange(len(names)) + offset, stats["mean"], 0.36, yerr=stats["std"],
                   color=colour, label=label, error_kw={"lw": 1})
        ax.axhline(0.5, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(names)), [n.replace(" ", "\n") for n in names])
        ax.set(title={"MICU": "Medical ICU", "SICU": "Surgical ICU"}[unit], ylim=(0, 1.05))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUROC (0.5 = guessing)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/full_cohort_data.csv"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not args.data.exists():
        print("Downloading the dataset from PhysioNet ...")
        download(args.data)
    frame = load(args.data)
    Path("results").mkdir(exist_ok=True)
    leakage_check(frame).round(4).to_csv("results/leakage_check.csv")
    scores = evaluate(frame, repeats=args.repeats)
    scores.to_csv("results/scores.csv", index=False)
    summary = scores.drop(columns="fold").groupby(["unit", "features", "model"], sort=False)
    summary = summary.agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.round(4).to_csv("results/summary.csv")
    plot(scores, "figures/auroc.png")
    print(summary[[c for c in summary if c.endswith("mean")]].round(3).to_string())


if __name__ == "__main__":
    main()
