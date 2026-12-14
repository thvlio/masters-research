import itertools
from pathlib import Path

import numpy as np
import pandas as pd
# import seaborn as sns
import shap
from matplotlib import colormaps
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold
# from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from config import Config as c


class SelectUncorrelated():

    def __init__(
                self,
                corr_thresh: float = 0.8
            ):
        self.corr_thresh = corr_thresh

    def fit(
                self,
                x: np.ndarray,
                y: np.ndarray
            ):
        df_corr = pd.concat((x, y), axis=1).corr()
        features = range(x.shape[1])
        dropped = set()
        for f_1, f_2 in itertools.combinations(features, 2):
            corr_1_2 = df_corr.abs().loc[f_1, f_2]
            if corr_1_2 > self.corr_thresh:
                corr_1_y = df_corr.abs().loc[f_1, 'class']
                corr_2_y = df_corr.abs().loc[f_2, 'class']
                drop = f_2 if corr_1_y > corr_2_y else f_1
                dropped.add(drop)
        self.selected = [f for f in features if f not in dropped]

    def transform(
                self,
                x: np.ndarray
            ):
        return x[:, self.selected]


def load_features(
            features_path: str | Path = c.FEATURES_PATH
        ) -> pd.DataFrame:
    return pd.read_csv(features_path, index_col=0)


def select_uncorrelated_features(
            x_train: pd.DataFrame,
            y_train: pd.Series,
            corr_thresh: float = 0.8
        ) -> list[str]:
    df_train_corr = pd.concat((x_train, y_train), axis=1).corr()
    features = x_train.columns
    dropped = set()
    for feat_1, feat_2 in itertools.combinations(features, 2):
        corr_1_2 = df_train_corr.abs().loc[feat_1, feat_2]
        if corr_1_2 > corr_thresh:
            corr_1_y = df_train_corr.abs().loc[feat_1, 'class']
            corr_2_y = df_train_corr.abs().loc[feat_2, 'class']
            drop = feat_2 if corr_1_y > corr_2_y else feat_1
            dropped.add(drop)
    selected = [f for f in features if f not in dropped]
    return selected


def create_classifier(
            model: str
        ) -> LogisticRegression | SVC:
    if model == 'lr':
        clf = LogisticRegression()
    elif model == 'svm-l':
        clf = SVC(kernel='linear')
    elif model == 'svm-rbf':
        clf = SVC(kernel='rbf')
    else:
        raise NotImplementedError
    return clf


def get_group_combinations(
            group_prefixes: str | list[str] | tuple[str]
        ) -> list[tuple[str]]:
    group_prefixes = [group_prefixes] if isinstance(group_prefixes, str) else group_prefixes
    return [c for r in range(1, len(group_prefixes) + 1) for c in sorted(itertools.combinations(group_prefixes, r), key=lambda e: 'edr' in e)]


def run_cv(
            df: pd.DataFrame,
            group_combos: list[list[str]],
            model_types: list[list[str]],
            cv_n_splits: int,
            cv_shuffle: bool,
            corr_thresh: float,
            kbest_k: int | str,
            progress: bool = True,
            with_shap: bool = False
        ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:

    metrics = []
    indices = []

    if with_shap:
        explanations = []

    for group_combo, model_type in tqdm(list(itertools.product(group_combos, model_types)), disable=not progress):

        # print(f'group_combo: {group_combo}\n')
        # print(f'model_type: {model_type}')

        features = df.columns.str.startswith(group_combo).tolist()

        df_x = df.loc[:, features]
        df_y = df.loc[:, 'class']

        if cv_shuffle:
            skf = StratifiedKFold(n_splits=cv_n_splits, shuffle=True, random_state=0)
        else:
            skf = StratifiedKFold(n_splits=cv_n_splits)

        all_fold_metrics = []
        if with_shap:
            all_fold_explanations = []

        for train_index, test_index in skf.split(df_x, df_y):

            # print(f'\tfold: {_i}\n')
            # print(train_index)
            # print(test_index)

            x_train = df_x.iloc[train_index, :]
            y_train = df_y.iloc[train_index]
            x_test = df_x.iloc[test_index, :]
            y_test = df_y.iloc[test_index]

            selected = select_uncorrelated_features(x_train, y_train, corr_thresh)
            x_train_uncorr = x_train.loc[:, selected]
            x_test_uncorr = x_test.loc[:, selected]

            kbest_k_bound = min(kbest_k, x_train_uncorr.shape[1]) if isinstance(kbest_k, int) else kbest_k
            kbest: SelectKBest = SelectKBest(k=kbest_k_bound).set_output(transform='pandas')
            x_train_kbest = kbest.fit_transform(x_train_uncorr, y_train)
            x_test_kbest = kbest.transform(x_test_uncorr)

            scaler: StandardScaler = StandardScaler().set_output(transform='pandas')
            x_train_scaled = scaler.fit_transform(x_train_kbest)
            x_test_scaled = scaler.transform(x_test_kbest)

            clf = create_classifier(model_type)
            clf.fit(x_train_scaled, y_train)
            y_pred = clf.predict(x_test_scaled)
            y_true = y_test.to_numpy()

            # pipeline = make_pipeline(

            # )

            # print(classification_report(y_true, y_pred, target_names=['control', 'diabetic']))
            # print(roc_auc_score(y_true, y_pred))

            # display(pd.DataFrame(classification_report(y_true, y_pred, target_names=['control', 'diabetic'], output_dict=True)))

            report = classification_report(y_true, y_pred, target_names=['control', 'diabetic'], output_dict=True, zero_division=0)
            roc_auc = roc_auc_score(y_true, y_pred)

            fold_metrics = {
                'accuracy': report['accuracy'],
                'precision': report['diabetic']['precision'],
                'recall': report['diabetic']['recall'],
                'specificity': report['control']['recall'],
                'f1-score': report['diabetic']['f1-score'],
                'roc-auc': roc_auc,
                'num_selected_features': x_train_scaled.shape[1],
                'num_total_features': x_train.shape[1],
                # 'num_subjects': df_x.shape[0]
            }

            all_fold_metrics.append(fold_metrics)

            if with_shap:
                explainer = shap.Explainer(clf.predict, x_train_scaled)
                explanation_train = explainer(x_train_scaled)
                explanation_test = explainer(x_test_scaled)
                all_fold_explanations.append((explanation_train, explanation_test, x_test_scaled))

        df_folds_metrics = pd.DataFrame(all_fold_metrics)
        s_mean_fold_metrics = df_folds_metrics.describe().apply(lambda col: f'{col["mean"]:.2f} ({col["std"]:.2f})', axis=0)

        metrics.append(s_mean_fold_metrics)
        indices.append((' + '.join(group_combo), model_type))

        if with_shap:
            explanations.append(all_fold_explanations)

    df_results = pd.DataFrame({i: m for m, i in zip(metrics, indices)}).T

    return (df_results, explanations) if with_shap else df_results


def set_css(
            s: str,
            use_std: bool
        ):
    v = float(s[:4]) if not use_std else 1.0 - float(s[6:10])
    r, g, b, _ = [int(round(255 * f)) for f in colormaps['RdYlGn'](v)]
    h = f'#{r:0>2x}{g:0>2x}{b:0>2x}'
    return f'background-color:{h};color:black;'


def highlight_results(
            df: pd.DataFrame,
            use_std: bool = False
        ):
    metric_cols = ['accuracy', 'precision', 'recall', 'specificity', 'f1-score', 'roc-auc']
    return df.style.map(set_css, use_std=use_std, subset=metric_cols)
