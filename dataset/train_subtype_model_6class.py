"""Phase 6: Train and evaluate 6-category LexDetect legal subtype classifiers.

Uses the active 6-category dataset (`dataset/legal_subtype_dataset.csv`, 157 docs)
and preserves the fixed held-out test split derived from the previous 7-category
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` benchmark
(127 training docs across 118 groups; 30 held-out test docs across 30 groups).

Preserves the original binary classifier (`model/model.pkl`, `model/vectorizer.pkl`),
all 7-category models/metadata, `app.py`, `database.py`, and `predictions.db`.
"""

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import string
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

csv.field_size_limit(min(sys.maxsize, 10_000_000))

BASE_DIR = Path(__file__).resolve().parent.parent
ACTIVE_DATASET_PATH = BASE_DIR / "dataset" / "legal_subtype_dataset.csv"
BACKUP_7CLASS_PATH = BASE_DIR / "dataset" / "backups" / "legal_subtype_dataset_7class_187records.csv"

MODEL_6CLASS_PATH = BASE_DIR / "model" / "legal_subtype_model_6class.pkl"
ENCODER_6CLASS_PATH = BASE_DIR / "model" / "legal_subtype_encoder_6class.pkl"
METADATA_6CLASS_PATH = BASE_DIR / "model" / "legal_subtype_metadata_6class.json"
REPORT_6CLASS_PATH = BASE_DIR / "dataset" / "subtype_evaluation_report_6class.json"

RANDOM_STATE = 42
N_OUTER_SPLITS = 5
N_INNER_CV_SPLITS = 4

SIX_CLASS_LABELS = [
    "Contract / Agreement",
    "Affidavit",
    "Court Order",
    "Petition",
    "Power of Attorney",
    "Other Legal Document",
]

SEVEN_CLASS_LABELS = [
    "Contract / Agreement",
    "Affidavit",
    "Court Order",
    "Legal Notice",
    "Petition",
    "Power of Attorney",
    "Other Legal Document",
]

_FALLBACK_ENGLISH_STOPWORDS = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it",
    "it's", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "s", "t", "can", "will", "just", "don", "don't", "should",
    "should've", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren",
    "aren't", "couldn", "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn",
    "hadn't", "hasn", "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn",
    "mightn't", "mustn", "mustn't", "needn", "needn't", "shan", "shan't", "shouldn",
    "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn",
    "wouldn't",
})


def _load_stopwords():
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except (LookupError, OSError):
        return _FALLBACK_ENGLISH_STOPWORDS


STOP_WORDS = _load_stopwords()


def clean_text(text: str) -> str:
    """Lowercase text, strip ASCII punctuation, and remove English stopwords (aligned with app.py)."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]
    return " ".join(words)


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            doc_id = (row.get("doc_id") or "").strip()
            if doc_id.upper().startswith("EXAMPLE"):
                continue
            rows.append({
                "doc_id": doc_id,
                "group_id": (row.get("group_id") or "").strip(),
                "subtype": (row.get("subtype") or "").strip(),
                "text": row.get("text") or "",
                "source_format": (row.get("source_format") or "").strip(),
            })
    return rows


def get_fixed_7class_test_doc_ids() -> set[str]:
    """Reproduce the exact held-out test doc_ids from the previous 7-class benchmark split."""
    rows_7 = load_rows(BACKUP_7CLASS_PATH)
    texts_7 = [clean_text(r["text"]) for r in rows_7]
    enc_7 = LabelEncoder()
    enc_7.classes_ = np.array(SEVEN_CLASS_LABELS, dtype=object)
    y_7 = enc_7.transform([r["subtype"] for r in rows_7])
    g_7 = np.array([r["group_id"] for r in rows_7])

    splitter = StratifiedGroupKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    _, test_idx_7 = next(splitter.split(texts_7, y_7, g_7))
    return {rows_7[i]["doc_id"] for i in test_idx_7}


def build_tfidf() -> TfidfVectorizer:
    """Consistent TF-IDF representation (same approach selected in Phase 3 training CV)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        min_df=2,
        max_df=0.65,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )


def build_candidate_specs():
    specs = []
    for c_val in (0.5, 1.0, 2.0, 5.0):
        specs.append({
            "name": f"LogisticRegression_C{c_val}",
            "family": "Logistic Regression",
            "params": {"C": c_val, "class_weight": "balanced"},
            "factory": lambda c=c_val: Pipeline([
                ("tfidf", build_tfidf()),
                ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
            ]),
        })
    for c_val in (0.25, 0.5, 1.0, 2.0):
        specs.append({
            "name": f"LinearSVM_C{c_val}",
            "family": "Linear SVM",
            "params": {"C": c_val, "class_weight": "balanced"},
            "factory": lambda c=c_val: Pipeline([
                ("tfidf", build_tfidf()),
                ("clf", LinearSVC(C=c, class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE)),
            ]),
        })
    for alpha in (0.05, 0.1, 0.25, 0.5, 1.0):
        specs.append({
            "name": f"MultinomialNB_alpha{alpha}",
            "family": "Multinomial Naive Bayes",
            "params": {"alpha": alpha},
            "factory": lambda a=alpha: Pipeline([
                ("tfidf", build_tfidf()),
                ("clf", MultinomialNB(alpha=a)),
            ]),
        })
    return specs


def evaluate_predictions(y_true, y_pred, labels_idx, target_names):
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    per_class = {}
    for i, name in enumerate(target_names):
        per_class[name] = {
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1": round(float(per_f1[i]), 4),
            "support": int(per_sup[i]),
        }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_confusion_matrix(cm_list, labels) -> str:
    short = [lbl.split("/")[0].strip()[:13] for lbl in labels]
    header = f"{'Actual \\ Pred':<16}" + "".join(f"{s:>14}" for s in short)
    lines = [header, "-" * len(header)]
    for i, row in enumerate(cm_list):
        lines.append(f"{short[i]:<16}" + "".join(f"{val:>14}" for val in row))
    return "\n".join(lines)


def main():
    rows = load_rows(ACTIVE_DATASET_PATH)
    unexpected = {r["subtype"] for r in rows} - set(SIX_CLASS_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected labels in active dataset: {sorted(unexpected)}")

    fixed_test_doc_ids = get_fixed_7class_test_doc_ids()
    train_idx = [i for i, r in enumerate(rows) if r["doc_id"] not in fixed_test_doc_ids]
    test_idx = [i for i, r in enumerate(rows) if r["doc_id"] in fixed_test_doc_ids]

    texts_cleaned = [clean_text(r["text"]) for r in rows]
    labels_raw = [r["subtype"] for r in rows]
    groups = np.array([r["group_id"] for r in rows])

    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    assert train_groups.isdisjoint(test_groups), f"Group overlap: {train_groups & test_groups}"

    encoder = LabelEncoder()
    encoder.classes_ = np.array(SIX_CLASS_LABELS, dtype=object)
    y = encoder.transform(labels_raw)
    labels_idx = list(range(len(SIX_CLASS_LABELS)))

    X_train = [texts_cleaned[i] for i in train_idx]
    y_train = y[train_idx]
    g_train = groups[train_idx]

    X_test = [texts_cleaned[i] for i in test_idx]
    y_test = y[test_idx]

    # Training-only 4-fold StratifiedGroupKFold CV for hyperparameter & model selection
    inner_cv = StratifiedGroupKFold(
        n_splits=N_INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    cv_runs = []
    for spec in build_candidate_specs():
        scores = cross_validate(
            spec["factory"](),
            X_train,
            y_train,
            groups=g_train,
            cv=inner_cv,
            scoring={"acc": "accuracy", "macro_f1": "f1_macro"},
        )
        cv_runs.append({
            "name": spec["name"],
            "family": spec["family"],
            "params": spec["params"],
            "cv_acc_mean": round(float(scores["test_acc"].mean()), 4),
            "cv_acc_std": round(float(scores["test_acc"].std()), 4),
            "cv_macro_f1_mean": round(float(scores["test_macro_f1"].mean()), 4),
            "cv_macro_f1_std": round(float(scores["test_macro_f1"].std()), 4),
            "_spec": spec,
        })

    # Rank strictly by training CV Macro F1, then CV Accuracy
    cv_runs.sort(key=lambda r: (r["cv_macro_f1_mean"], r["cv_acc_mean"]), reverse=True)

    best_per_family = {}
    for run in cv_runs:
        fam = run["family"]
        if fam not in best_per_family:
            best_per_family[fam] = run

    selected_run = cv_runs[0]

    # Lock & fit the 3 best-in-family models on training data ONLY; evaluate each once on test for reporting
    family_results = {}
    selected_pipeline = None
    for fam in ("Logistic Regression", "Linear SVM", "Multinomial Naive Bayes"):
        run = best_per_family[fam]
        pipe = run["_spec"]["factory"]()
        pipe.fit(X_train, y_train)
        if run["name"] == selected_run["name"]:
            selected_pipeline = pipe

        y_tr_pred = pipe.predict(X_train)
        y_te_pred = pipe.predict(X_test)
        tr_metrics = evaluate_predictions(y_train, y_tr_pred, labels_idx, SIX_CLASS_LABELS)
        te_metrics = evaluate_predictions(y_test, y_te_pred, labels_idx, SIX_CLASS_LABELS)
        family_results[fam] = {
            "config_name": run["name"],
            "params": run["params"],
            "cv_acc_mean": run["cv_acc_mean"],
            "cv_acc_std": run["cv_acc_std"],
            "cv_macro_f1_mean": run["cv_macro_f1_mean"],
            "cv_macro_f1_std": run["cv_macro_f1_std"],
            "train_metrics": tr_metrics,
            "test_metrics": te_metrics,
            "classification_report_text": classification_report(
                y_test, y_te_pred, labels=labels_idx, target_names=SIX_CLASS_LABELS, digits=4, zero_division=0
            ),
        }

    # Save 6-class model artifacts separately
    with MODEL_6CLASS_PATH.open("wb") as f:
        pickle.dump(selected_pipeline, f)

    with ENCODER_6CLASS_PATH.open("wb") as f:
        pickle.dump(encoder, f)

    split_counts = {}
    tr_cnt = Counter(labels_raw[i] for i in train_idx)
    te_cnt = Counter(labels_raw[i] for i in test_idx)
    for lbl in SIX_CLASS_LABELS:
        split_counts[lbl] = {
            "total": tr_cnt[lbl] + te_cnt[lbl],
            "train_docs": tr_cnt[lbl],
            "test_docs": te_cnt[lbl],
            "train_groups": len({groups[i] for i in train_idx if labels_raw[i] == lbl}),
            "test_groups": len({groups[i] for i in test_idx if labels_raw[i] == lbl}),
        }

    metadata_6 = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(ACTIVE_DATASET_PATH.relative_to(BASE_DIR)),
        "total_documents": len(rows),
        "distinct_groups": len(set(groups.tolist())),
        "split_strategy": "Fixed held-out group split matching 7-class StratifiedGroupKFold(n_splits=5, random_state=42, fold=0) minus Legal Notice",
        "group_overlap_count": len(train_groups & test_groups),
        "train_documents": len(train_idx),
        "train_distinct_groups": len(train_groups),
        "test_documents": len(test_idx),
        "test_distinct_groups": len(test_groups),
        "split_counts": split_counts,
        "selected_model_family": selected_run["family"],
        "selected_model_name": selected_run["name"],
        "selected_params": selected_run["params"],
        "selection_criterion": "Highest training-only 4-fold StratifiedGroupKFold CV Macro F1",
        "tfidf_config": {
            "ngram_range": [1, 2],
            "max_features": 15000,
            "min_df": 2,
            "max_df": 0.65,
            "sublinear_tf": True,
            "token_pattern": r"(?u)\b[a-z]{3,}\b",
        },
        "vocab_size": len(selected_pipeline.named_steps["tfidf"].vocabulary_),
        "label_mapping": {lbl: int(i) for i, lbl in enumerate(SIX_CLASS_LABELS)},
        "selected_train_cv_4fold": {
            "accuracy_mean": selected_run["cv_acc_mean"],
            "accuracy_std": selected_run["cv_acc_std"],
            "macro_f1_mean": selected_run["cv_macro_f1_mean"],
            "macro_f1_std": selected_run["cv_macro_f1_std"],
        },
        "selected_train_metrics": family_results[selected_run["family"]]["train_metrics"],
        "selected_test_metrics": family_results[selected_run["family"]]["test_metrics"],
    }
    METADATA_6CLASS_PATH.write_text(json.dumps(metadata_6, indent=2), encoding="utf-8")

    eval_report = {
        "created_at_utc": metadata_6["created_at_utc"],
        "dataset_summary": {
            "total_documents": len(rows),
            "overall_distinct_groups": len(set(groups.tolist())),
            "train_documents": len(train_idx),
            "train_distinct_groups": len(train_groups),
            "test_documents": len(test_idx),
            "test_distinct_groups": len(test_groups),
            "split_counts": split_counts,
        },
        "all_cv_runs": [{k: v for k, v in r.items() if k != "_spec"} for r in cv_runs],
        "family_comparison": family_results,
        "selected_model": selected_run["name"],
    }
    REPORT_6CLASS_PATH.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    # Terminal Report
    print("=== LexDetect Phase 6: 6-Category Subtype Training & Evaluation ===")
    print(f"Dataset: {ACTIVE_DATASET_PATH.name} ({len(rows)} docs, {len(set(groups))} groups)")
    print(f"Train: {len(train_idx)} docs ({len(train_groups)} groups) | Held-Out Test: {len(test_idx)} docs ({len(test_groups)} groups) | Overlap: {len(train_groups & test_groups)}")
    print("\n--- Split Counts by Category ---")
    print(f"{'Category':<24} | {'Total':>5} | {'Train Docs (Grps)':>17} | {'Test Docs (Grps)':>16}")
    print("-" * 72)
    for lbl in SIX_CLASS_LABELS:
        sc = split_counts[lbl]
        print(f"{lbl:<24} | {sc['total']:>5} | {sc['train_docs']:>7} ({sc['train_groups']:>3} grp)   | {sc['test_docs']:>6} ({sc['test_groups']:>3} grp)")

    print("\n--- 3-Model Comparison (Training CV vs Held-Out Test) ---")
    print(f"{'Model Family':<25} | {'Best Config':<26} | {'Train Acc':>9} | {'CV Acc (std)':>15} | {'CV F1 (std)':>15} | {'Test Acc':>8} | {'Test P / R / F1':>21}")
    print("-" * 134)
    for fam in ("Logistic Regression", "Linear SVM", "Multinomial Naive Bayes"):
        fr = family_results[fam]
        te = fr["test_metrics"]
        tr = fr["train_metrics"]
        print(
            f"{fam:<25} | {fr['config_name']:<26} | {tr['accuracy']:>9.4f} | "
            f"{fr['cv_acc_mean']:.4f}+/-{fr['cv_acc_std']:.4f} | "
            f"{fr['cv_macro_f1_mean']:.4f}+/-{fr['cv_macro_f1_std']:.4f} | "
            f"{te['accuracy']:>8.4f} | {te['macro_precision']:.4f}/{te['macro_recall']:.4f}/{te['macro_f1']:.4f}"
        )

    print(f"\nSELECTED BEST MODEL (by Training CV Macro F1): {selected_run['name']} ({selected_run['family']})")

    for fam in ("Logistic Regression", "Linear SVM", "Multinomial Naive Bayes"):
        fr = family_results[fam]
        print(f"\n=== Detailed Held-Out Test Metrics: {fr['config_name']} ({fam}) ===")
        print(fr["classification_report_text"].rstrip())
        print(format_confusion_matrix(fr["test_metrics"]["confusion_matrix"], SIX_CLASS_LABELS))

    print("\nSaved 6-Category Artifacts:")
    print(f"  Model    : {MODEL_6CLASS_PATH}")
    print(f"  Encoder  : {ENCODER_6CLASS_PATH}")
    print(f"  Metadata : {METADATA_6CLASS_PATH}")
    print(f"  Report   : {REPORT_6CLASS_PATH}")


if __name__ == "__main__":
    main()
