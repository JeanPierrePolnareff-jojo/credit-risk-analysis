"""Compare the submitted baseline with a validation-tuned logistic model.

Threshold selection uses validation predictions. The test split was inspected
in an earlier iteration, so it is not a pristine final audit. Educational use only.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / 'credit_default_data.xls'
OUT = Path(__file__).parent / 'outputs'
SEED = 42

def metrics(y, probability, threshold):
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'threshold': float(threshold), 'accuracy': accuracy_score(y, pred),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0),
            'f1': f1_score(y, pred, zero_division=0),
            'roc_auc': roc_auc_score(y, probability),
            'average_precision': average_precision_score(y, probability),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}

def main():
    df = pd.read_excel(DATA, header=1)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={'default payment next month': 'DEFAULT'})
    y = df['DEFAULT'].astype(int)
    X = df.drop(columns=['ID', 'DEFAULT'])
    # Same original outer split, so results compare on exactly the same test records.
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=.2, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=.25, random_state=SEED, stratify=y_dev)

    amounts = ['LIMIT_BAL'] + [f'BILL_AMT{i}' for i in range(1, 7)] + [f'PAY_AMT{i}' for i in range(1, 7)]
    original_features = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'] + [f'BILL_AMT{i}' for i in range(1, 7)] + [f'PAY_AMT{i}' for i in range(1, 7)]
    original_train = X_dev[original_features].copy()
    original_test = X_test[original_features].copy()
    original_train[amounts] /= 10000
    original_test[amounts] /= 10000
    original = LogisticRegression(max_iter=500).fit(original_train, y_dev)
    original_prob = original.predict_proba(original_test)[:, 1]

    categorical = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical = [c for c in X.columns if c not in categorical]
    transformer = ColumnTransformer([
        ('numbers', StandardScaler(), numerical),
        ('categories', OneHotEncoder(handle_unknown='ignore'), categorical),
    ])
    model = Pipeline([('features', transformer), ('classifier', LogisticRegression(max_iter=2000, random_state=SEED))])
    model.fit(X_train, y_train)
    val_prob = model.predict_proba(X_val)[:, 1]
    # Choose highest precision among validation thresholds with recall >= 0.65.
    # Thresholds are fixed before looking at the test labels.
    candidates = np.linspace(.01, .99, 99)
    eligible = [(precision_score(y_val, val_prob >= t, zero_division=0), t)
                for t in candidates if recall_score(y_val, val_prob >= t, zero_division=0) >= .65]
    if not eligible:
        raise RuntimeError('No validation threshold meets the recall target.')
    _, threshold = max(eligible)
    prob = model.predict_proba(X_test)[:, 1]
    # Tree model and hyperparameters are selected using validation average precision.
    # The test split has been inspected in the earlier logistic-model iteration;
    # it is therefore a comparison holdout, not a wholly untouched final audit.
    candidates_tree = []
    for leaf in (30, 100, 300):
        tree = HistGradientBoostingClassifier(max_iter=160, learning_rate=.05,
                    max_leaf_nodes=15, min_samples_leaf=leaf,
                    l2_regularization=1, random_state=SEED)
        tree.fit(X_train, y_train)
        vp = tree.predict_proba(X_val)[:, 1]
        candidates_tree.append((average_precision_score(y_val, vp), leaf, tree, vp))
    _, leaf, tree, tree_val = max(candidates_tree, key=lambda item: item[0])
    feasible = [(precision_score(y_val, tree_val >= t, zero_division=0), t)
                for t in np.linspace(.01, .99, 99)
                if recall_score(y_val, tree_val >= t, zero_division=0) >= .65]
    _, tree_threshold = max(feasible)
    tree_test = tree.predict_proba(X_test)[:, 1]
    # A second, balanced choice maximizes F1 on validation only.
    grid = np.linspace(.01, .99, 99)
    balanced_threshold = max(grid, key=lambda t: (f1_score(y_val, tree_val >= t, zero_division=0), t))
    result = {'split': {'train': len(y_train), 'validation': len(y_val), 'test': len(y_test)},
              'selection_rule': 'highest validation precision among thresholds achieving at least 65% validation recall',
              'validation_selected': metrics(y_val, val_prob, threshold),
              'original_baseline_test': metrics(y_test, original_prob, .5),
              'improved_default_threshold_test': metrics(y_test, prob, .5),
              'improved_validation_selected_threshold_test': metrics(y_test, prob, threshold),
              'tree_min_samples_leaf': leaf,
              'tree_validation': metrics(y_val, tree_val, tree_threshold),
              'tree_test': metrics(y_test, tree_test, tree_threshold),
              'balanced_selection_rule': 'maximum validation F1 over thresholds 0.01 to 0.99',
              'balanced_validation': metrics(y_val, tree_val, balanced_threshold),
              'balanced_test': metrics(y_test, tree_test, balanced_threshold),
              'comparison_test_30_percent': metrics(y_test, tree_test, .30),
              'comparison_test_35_percent': metrics(y_test, tree_test, .35),
              'test_positive_prevalence': float(y_test.mean())}
    OUT.mkdir(exist_ok=True)
    (OUT / 'model_metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
