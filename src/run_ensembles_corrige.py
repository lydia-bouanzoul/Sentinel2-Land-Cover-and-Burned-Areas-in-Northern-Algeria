
"""T4 - Bagging, XGBoost, Stacking OOF, leakage check and diversity."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.bands import EUROSAT_CLASSES
from src.evaluate import (
    log_result, save_predictions, transfer_metrics,
    git_commit, bootstrap_ci
)

try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_XGB = False
    warnings.warn("XGBoost absent : utilisation de HistGradientBoosting.")

K = len(EUROSAT_CLASSES)


# ---------------------------------------------------------
# 1. Chargement des données
# ---------------------------------------------------------

def load_all(root, splits_csv, ssl_name="simclr_A"):
    root = Path(root)
    fc = root / "features"
    fs = root / "upload_task3" / "task3_ssl" / "features"

    splits_csv = Path(splits_csv)
    if not splits_csv.is_absolute():
        splits_csv = root / splits_csv

    D = {}

    for sp in ["train", "val", "test", "algeria"]:
        cl = np.nan_to_num(
            np.load(fc / f"classical_{sp}.npy").astype(np.float32)
        )
        ssl = np.nan_to_num(
            np.load(fs / f"{ssl_name}_{sp}.npy").astype(np.float32)
        )
        y = np.load(fs / f"labels_{sp}.npy").astype(int)

        if not (len(cl) == len(ssl) == len(y)):
            raise ValueError(
                f"{sp}: tailles incompatibles : "
                f"classical={len(cl)}, SSL={len(ssl)}, labels={len(y)}"
            )

        D[sp] = {"cl": cl, "ssl": ssl, "y": y}

    df = pd.read_csv(splits_csv)

    D["rows"] = {
        sp: df.index[df["split"] == sp].to_numpy()
        for sp in ["train", "val", "test"]
    }
    D["rows"]["algeria"] = np.arange(len(D["algeria"]["y"]))
    D["df"] = df

    for sp in ["train", "val", "test"]:
        if len(D["rows"][sp]) != len(D[sp]["y"]):
            raise ValueError(
                f"{sp}: {len(D['rows'][sp])} lignes dans le CSV "
                f"mais {len(D[sp]['y'])} exemples dans les features."
            )

    print("Données chargées :")
    for sp in ["train", "val", "test", "algeria"]:
        print(
            f"  {sp:8s} classical={D[sp]['cl'].shape}, "
            f"SSL={D[sp]['ssl'].shape}, labels={D[sp]['y'].shape}"
        )

    return D


def budget_positions(D, budget, seed):
    if budget >= 1.0:
        return np.arange(len(D["train"]["y"]))

    col = f"frac{budget}_seed{seed}"
    if col not in D["df"].columns:
        raise ValueError(f"Colonne de budget introuvable : {col}")

    train_rows = D["rows"]["train"]
    keep = D["df"].index[
        (D["df"]["split"] == "train") &
        (D["df"][col] == 1)
    ].to_numpy()

    positions = np.searchsorted(train_rows, keep)

    if len(positions) == 0:
        raise ValueError(f"Aucun exemple sélectionné pour {col}")

    return positions


def feats(D, split, kind, pos=None):
    d = D[split]

    if kind == "classical":
        X = d["cl"]
    elif kind == "ssl":
        X = d["ssl"]
    elif kind == "both":
        X = np.hstack([d["cl"], d["ssl"]])
    else:
        raise ValueError(f"Type de features inconnu : {kind}")

    return X if pos is None else X[pos]


# ---------------------------------------------------------
# 2. Probabilités avec les 10 classes
# ---------------------------------------------------------

def full_proba(model, X):
    """Replace les probabilités dans les colonnes des 10 classes EuroSAT."""
    P_local = model.predict_proba(X)
    classes = np.asarray(model.classes_, dtype=int)

    P = np.zeros((len(X), K), dtype=np.float64)
    P[:, classes] = P_local

    return P


def tree_proba(tree, X):
    P = np.zeros((len(X), K), dtype=np.float64)
    classes = np.asarray(tree.classes_, dtype=int)
    P[:, classes] = tree.predict_proba(X)
    return P


# ---------------------------------------------------------
# 3. XGBoost
# ---------------------------------------------------------

class XGBWrapper:
    """Conserve les identifiants originaux des classes."""

    def __init__(self, model, classes):
        self.model = model
        self.classes_ = np.asarray(classes, dtype=int)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def fit_xgb(Xtr, ytr, seed):
    """
    Entraîne XGBoost uniquement avec les données d'entraînement.
    Aucune donnée ni étiquette de validation n'est utilisée ici.
    Cela garantit aussi un entraînement correct dans les folds OOF.
    """
    classes = np.unique(ytr)

    if len(classes) < 2:
        raise ValueError(
            "XGBoost nécessite au moins deux classes dans le train."
        )

    # XGBoost attend des étiquettes consécutives : 0, 1, 2, ...
    # On conserve ensuite les identifiants originaux dans XGBWrapper.
    mapping = {int(c): i for i, c in enumerate(classes)}
    ytr_mapped = np.array([mapping[int(v)] for v in ytr])

    if HAVE_XGB:
        model = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            eval_metric="mlogloss"
        )

        # Pas d'early stopping sur le jeu de validation :
        # le modèle est entraîné uniquement sur Xtr et ytr.
        model.fit(Xtr, ytr_mapped, verbose=False)

    else:
        model = HistGradientBoostingClassifier(
            max_iter=200,
            early_stopping=True,
            random_state=seed
        )
        model.fit(Xtr, ytr_mapped)

    return XGBWrapper(model, classes)


# ---------------------------------------------------------
# 4. Modèles de base
# ---------------------------------------------------------

def base_models(seed):
    return {
        "svm": (
            "classical",
            lambda: SVC(
                C=10,
                gamma="scale",
                probability=True,
                random_state=seed
            )
        ),
        "rf": (
            "classical",
            lambda: RandomForestClassifier(
                n_estimators=300,
                n_jobs=-1,
                random_state=seed
            )
        ),
        "xgb": ("both", lambda: None),
        "lp": (
            "ssl",
            lambda: LogisticRegression(
                C=1.0,
                max_iter=2000
            )
        )
    }


def fit_base(name, kind, constructor, D, positions, seed):
    Xtr = feats(D, "train", kind, positions)
    ytr = D["train"]["y"][positions]

    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(Xtr)

    if name == "xgb":
        # XGBoost ne reçoit que les données d'entraînement.
        model = fit_xgb(Xtr_scaled, ytr, seed)
    else:
        model = constructor()
        model.fit(Xtr_scaled, ytr)

    return scaler, model


def predict_base(scaler, model, D, split, kind):
    X = scaler.transform(feats(D, split, kind))
    return full_proba(model, X)


# ---------------------------------------------------------
# 5. Évaluation et sauvegarde
# ---------------------------------------------------------

def score_and_log(
    results_csv, preds_dir, method, budget, seed,
    predictions, D, commit, note=""
):
    for split in ["val", "test", "algeria"]:
        P = predictions[split]

        save_predictions(
            Path(preds_dir) /
            f"{method}_b{budget}_seed{seed}_{split}.csv",
            P,
            D[split]["y"],
            D["rows"][split],
            EUROSAT_CLASSES
        )

        if split in ["val", "test"]:
            y_true = D[split]["y"]
            y_pred = P.argmax(axis=1)

            row = {
                "task": "T4",
                "method": method,
                "budget": budget,
                "seed": seed,
                "split": split,
                "macro_f1": f1_score(
                    y_true, y_pred,
                    labels=list(range(K)),
                    average="macro",
                    zero_division=0
                ),
                "accuracy": accuracy_score(y_true, y_pred),
                "commit": commit,
                "note": note
            }

            if split == "test":
                lo, hi = bootstrap_ci(
                    y_true, y_pred,
                    labels=list(range(K))
                )
                row["macro_f1_ci_low"] = lo
                row["macro_f1_ci_high"] = hi

        else:
            tm = transfer_metrics(P, D["algeria"]["y"])

            row = {
                "task": "T4",
                "method": method,
                "budget": budget,
                "seed": seed,
                "split": "algeria",
                "macro_f1": tm["macro_f1"],
                "accuracy": tm["accuracy"],
                "macro_f1_ci_low": tm["macro_f1_ci_low"],
                "macro_f1_ci_high": tm["macro_f1_ci_high"],
                "unknown_auroc": tm.get("unknown_auroc"),
                "commit": commit,
                "note": "5 shared classes; Other excluded from F1"
            }

        log_result(results_csv, **row)


# ---------------------------------------------------------
# 6. Bagging et erreur OOB
# ---------------------------------------------------------

def bagging_oob(
    D, budget, seed, results_csv, preds_dir,
    commit, curve_rows, n_trees=300
):
    positions = budget_positions(D, budget, seed)

    Xtr = feats(D, "train", "classical", positions)
    ytr = D["train"]["y"][positions]

    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    Xva = scaler.transform(feats(D, "val", "classical"))
    yva = D["val"]["y"]

    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=seed),
        n_estimators=n_trees,
        bootstrap=True,
        n_jobs=-1,
        random_state=seed
    )
    bag.fit(Xtr, ytr)

    # Toujours 10 colonnes, même si certaines classes manquent.
    P_oob = np.zeros((len(ytr), K))
    count_oob = np.zeros(len(ytr))
    P_val = np.zeros((len(Xva), K))

    checkpoints = set(
        list(range(10, 101, 10)) +
        [150, 200, 250, n_trees]
    )

    for i, (tree, samples, features) in enumerate(
        zip(
            bag.estimators_,
            bag.estimators_samples_,
            bag.estimators_features_
        ),
        start=1
    ):
        oob_mask = np.ones(len(ytr), dtype=bool)
        oob_mask[samples] = False

        if oob_mask.any():
            P_oob[oob_mask] += tree_proba(
                tree, Xtr[oob_mask][:, features]
            )
            count_oob[oob_mask] += 1

        P_val += tree_proba(tree, Xva[:, features])

        if i in checkpoints:
            valid_oob = count_oob > 0

            if valid_oob.any():
                pred_oob = P_oob[valid_oob].argmax(axis=1)
                oob_error = np.mean(
                    pred_oob != ytr[valid_oob]
                )
            else:
                oob_error = np.nan

            pred_val = P_val.argmax(axis=1)
            val_error = np.mean(pred_val != yva)

            curve_rows.append({
                "budget": budget,
                "seed": seed,
                "n_trees": i,
                "oob_error": oob_error,
                "val_error": val_error,
                "oob_coverage": valid_oob.mean()
            })

    predictions = {
        split: full_proba(
            bag,
            scaler.transform(feats(D, split, "classical"))
        )
        for split in ["val", "test", "algeria"]
    }

    score_and_log(
        results_csv, preds_dir,
        "bagging", budget, seed,
        predictions, D, commit,
        note=f"Bagging avec {n_trees} arbres"
    )


# ---------------------------------------------------------
# 7. XGBoost : classical, SSL et combinaison
# ---------------------------------------------------------

def xgb_runs(D, budget, seed, results_csv, preds_dir, commit):
    positions = budget_positions(D, budget, seed)

    for tag, kind in [
        ("xgb_classical", "classical"),
        ("xgb_ssl", "ssl"),
        ("xgb_both", "both")
    ]:
        scaler, model = fit_base(
            "xgb", kind, None,
            D, positions, seed
        )

        predictions = {
            split: predict_base(scaler, model, D, split, kind)
            for split in ["val", "test", "algeria"]
        }

        score_and_log(
            results_csv, preds_dir,
            tag, budget, seed,
            predictions, D, commit
        )


# ---------------------------------------------------------
# 8. Stacking OOF, stacking avec fuite et moyenne
# ---------------------------------------------------------

def meta_features(probability_list):
    return np.hstack([
        np.log(np.clip(P, 1e-6, 1.0))
        for P in probability_list
    ])


def stacking(
    D, budget, seed, results_csv,
    preds_dir, commit, names, folds=5
):
    positions = budget_positions(D, budget, seed)
    ytr = D["train"]["y"][positions]

    # Nombre de folds limité par la classe la moins représentée.
    _, counts = np.unique(ytr, return_counts=True)
    min_count = int(counts.min())

    if min_count < 2:
        raise ValueError(
            "Stacking impossible : au moins une classe a moins "
            "de 2 exemples dans ce budget."
        )

    n_folds = min(folds, min_count)

    models = base_models(seed)
    selected = {name: models[name] for name in names}

    cv = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed
    )

    # Prédictions Out-of-Fold.
    oof = {
        name: np.zeros((len(positions), K))
        for name in names
    }

    for fold, (train_idx, valid_idx) in enumerate(
        cv.split(np.zeros(len(ytr)), ytr), start=1
    ):
        print(f"    Fold {fold}/{n_folds}", flush=True)

        for name, (kind, constructor) in selected.items():
            scaler, model = fit_base(
                name, kind, constructor,
                D, positions[train_idx], seed
            )

            X_valid = scaler.transform(
                feats(D, "train", kind, positions[valid_idx])
            )
            oof[name][valid_idx] = full_proba(model, X_valid)

    # Réentraînement sur tout le sous-ensemble train.
    full = {}
    in_sample = {}

    for name, (kind, constructor) in selected.items():
        scaler, model = fit_base(
            name, kind, constructor,
            D, positions, seed
        )

        full[name] = {
            split: predict_base(scaler, model, D, split, kind)
            for split in ["val", "test", "algeria"]
        }

        # Utilisé uniquement pour démontrer la fuite de données.
        X_train = scaler.transform(
            feats(D, "train", kind, positions)
        )
        in_sample[name] = full_proba(model, X_train)

    # Stacking OOF correct.
    meta = LogisticRegression(C=1.0, max_iter=3000)
    meta.fit(
        meta_features([oof[name] for name in names]),
        ytr
    )

    stack_predictions = {
        split: full_proba(
            meta,
            meta_features([full[name][split] for name in names])
        )
        for split in ["val", "test", "algeria"]
    }

    score_and_log(
        results_csv, preds_dir,
        "stack", budget, seed,
        stack_predictions, D, commit,
        note=f"Stacking OOF, {n_folds} folds, bases={names}"
    )

    # DÉMONSTRATION UNIQUEMENT — NE PAS UTILISER POUR LES RÉSULTATS.
    # Stacking volontairement incorrect : le méta-modèle est entraîné
    # sur des prédictions in-sample produites sur les mêmes données
    # que celles utilisées pour entraîner les modèles de base.
    # Cette variante contient une fuite de données et doit être exclue
    # de toute comparaison scientifique des performances.
    meta_leaky = LogisticRegression(C=1.0, max_iter=3000)
    meta_leaky.fit(
        meta_features([in_sample[name] for name in names]),
        ytr
    )

    leaky_predictions = {
        split: full_proba(
            meta_leaky,
            meta_features([full[name][split] for name in names])
        )
        for split in ["val", "test", "algeria"]
    }

    score_and_log(
        results_csv, preds_dir,
        "stack_leaky", budget, seed,
        leaky_predictions, D, commit,
        note="ATTENTION : stacking volontairement avec fuite"
    )

    # Moyenne simple des probabilités des modèles de base.
    avg_predictions = {
        split: np.mean(
            [full[name][split] for name in names],
            axis=0
        )
        for split in ["val", "test", "algeria"]
    }

    score_and_log(
        results_csv, preds_dir,
        "avg", budget, seed,
        avg_predictions, D, commit,
        note="Moyenne simple des probabilités"
    )

    # Comparaison stacking / moyenne uniquement sur validation.
    # Le jeu de test doit rester réservé à l'évaluation finale.
    comparison = []

    for split in ["val"]:
        y_true = D[split]["y"]

        for method, predictions in [
            ("stack", stack_predictions),
            ("avg", avg_predictions)
        ]:
            y_pred = predictions[split].argmax(axis=1)

            comparison.append({
                "budget": budget,
                "seed": seed,
                "split": split,
                "method": method,
                "macro_f1": f1_score(
                    y_true, y_pred,
                    labels=list(range(K)),
                    average="macro",
                    zero_division=0
                ),
                "accuracy": accuracy_score(y_true, y_pred)
            })

    # Diversité : corrélation entre les erreurs des modèles de base
    # calculée sur validation, sans exploiter le jeu de test pour l'analyse.
    errors = {
        name: (
            full[name]["val"].argmax(axis=1) != D["val"]["y"]
        ).astype(float)
        for name in names
    }

    correlation = pd.DataFrame(errors).corr()
    correlation.insert(0, "budget", budget)
    correlation.insert(1, "seed", seed)

    return correlation, comparison


# ---------------------------------------------------------
# 9. Programme principal
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--splits",
        default="splits/eurosat_splits.csv"
    )
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[0.01, 0.1]
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2]
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=["bagging", "xgb", "stack"]
    )
    parser.add_argument(
        "--base",
        nargs="+",
        default=["svm", "rf", "xgb", "lp"]
    )
    parser.add_argument("--ssl", default="simclr_A")

    args = parser.parse_args()

    root = Path(args.root)
    D = load_all(root, args.splits, args.ssl)

    results_dir = root / "results"
    preds_dir = root / "preds"
    figures_dir = root / "figures"

    results_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_csv = results_dir / "results.csv"
    commit = git_commit(REPO_PATH if (REPO_PATH := root / "upload_to_github").exists() else root)

    curve_rows = []
    correlations = []
    comparisons = []

    for budget in args.budgets:
        for seed in args.seeds:
            print(
                f"\n========== Budget {budget} | Seed {seed} ==========",
                flush=True
            )

            if "bagging" in args.only:
                print("Bagging + OOB...", flush=True)
                bagging_oob(
                    D, budget, seed,
                    results_csv, preds_dir,
                    commit, curve_rows
                )

            if "xgb" in args.only:
                print("XGBoost...", flush=True)
                xgb_runs(
                    D, budget, seed,
                    results_csv, preds_dir, commit
                )

            if "stack" in args.only:
                print("Stacking OOF...", flush=True)
                corr, comp = stacking(
                    D, budget, seed,
                    results_csv, preds_dir,
                    commit, args.base
                )
                correlations.append(corr)
                comparisons.extend(comp)

    if curve_rows:
        curve_df = pd.DataFrame(curve_rows)
        curve_df.to_csv(
            results_dir / "task4_oob_curve.csv",
            index=False
        )

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            1, len(args.budgets),
            figsize=(5 * len(args.budgets), 4),
            squeeze=False
        )

        for ax, budget in zip(axes[0], args.budgets):
            subset = curve_df[curve_df["budget"] == budget]

            grouped = subset.groupby("n_trees").agg(
                oob_mean=("oob_error", "mean"),
                oob_std=("oob_error", "std"),
                val_mean=("val_error", "mean"),
                val_std=("val_error", "std")
            )

            ax.errorbar(
                grouped.index, grouped["oob_mean"],
                yerr=grouped["oob_std"].fillna(0),
                marker="o", label="OOB error"
            )
            ax.errorbar(
                grouped.index, grouped["val_mean"],
                yerr=grouped["val_std"].fillna(0),
                marker="s", label="Validation error"
            )

            ax.set_title(f"{budget * 100:g}% labels")
            ax.set_xlabel("Number of trees")
            ax.set_ylabel("Error")
            ax.legend()
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(figures_dir / "task4_oob.png", dpi=150)
        plt.close(fig)

    if correlations:
        pd.concat(correlations, ignore_index=True).to_csv(
            results_dir / "task4_error_correlation.csv",
            index=False
        )

    if comparisons:
        pd.DataFrame(comparisons).to_csv(
            results_dir / "task4_stacking_vs_avg.csv",
            index=False
        )

    print("\nT4 terminé.")
    print("Résultats :", results_csv)
    print("Prédictions :", preds_dir)
    print("Courbe OOB :", results_dir / "task4_oob_curve.csv")
    print("Comparaison stacking/avg :", results_dir / "task4_stacking_vs_avg.csv")


if __name__ == "__main__":
    main()