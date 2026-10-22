import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif

RANDOM_SEED = 2046
P_VALUE_THRESHOLD = 0.01
MI_MEAN_RATIO = 0.1
CAT_MAX_UNIQUE = 10

DEFAULT_FEATURE_DIR = 'featuresCreation'
FILTER_DIR = 'filter'

TRAIN_INPUT_FILE = 'train_CreateFeatures_OE.csv'
TEST_INPUT_FILE = 'test_CreateFeatures_OE.csv'


def split_categorical_numerical(xtrain: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    columns_cat = [col for col in xtrain.columns if len(np.unique(xtrain[col])) <= CAT_MAX_UNIQUE]
    columns_num = [col for col in xtrain.columns if col not in columns_cat]
    return xtrain[columns_cat], xtrain[columns_num]


def chi2_select(xtrain_cat: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    chi2_p = chi2(xtrain_cat, ytrain)[1]
    return [col for p_value, col in zip(chi2_p, xtrain_cat.columns) if p_value < P_VALUE_THRESHOLD]


def mutual_info_select(xtrain: pd.DataFrame, ytrain: pd.DataFrame, discrete: bool) -> List[str]:
    mi = mutual_info_classif(xtrain, ytrain, discrete_features=discrete, random_state=RANDOM_SEED)
    mi_threshold = mi.mean() * MI_MEAN_RATIO
    return [col for mi_value, col in zip(mi, xtrain.columns) if mi_value > mi_threshold]


def select_categorical_columns(xtrain_cat: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    chi2_cols = chi2_select(xtrain_cat, ytrain)
    mi_cols = mutual_info_select(xtrain_cat, ytrain, discrete=True)
    return sorted(list(set(chi2_cols) & set(mi_cols)))


def f_classif_select(xtrain_num: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    f_classif_p = f_classif(xtrain_num, ytrain)[1]
    return [col for p_value, col in zip(f_classif_p, xtrain_num.columns) if p_value < P_VALUE_THRESHOLD]


def select_numerical_columns(xtrain_num: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    f_classif_cols = f_classif_select(xtrain_num, ytrain)
    mi_cols = mutual_info_select(xtrain_num, ytrain, discrete=False)
    return sorted(list(set(f_classif_cols) & set(mi_cols)))


def load_inputs(samplename: str, outdir: str, isotype: str,
                feature_dir: str = DEFAULT_FEATURE_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    paths = {
        'train': os.path.join(outdir, samplename, isotype, feature_dir, TRAIN_INPUT_FILE),
        'test': os.path.join(outdir, samplename, isotype, feature_dir, TEST_INPUT_FILE),
    }
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")

    xtrain = pd.read_csv(paths['train'], sep='\t')
    xtest = pd.read_csv(paths['test'], sep='\t')
    return xtrain, xtest


def main(samplename: str, outdir: str, isotype: str,
         feature_dir: str = DEFAULT_FEATURE_DIR) -> None:
    xtrain, xtest = load_inputs(samplename, outdir, isotype, feature_dir)

    ytrain = xtrain[['Flag']]
    xtrain = xtrain.drop(['Flag'], axis=1)

    ytest = xtest[['Flag']]
    xtest = xtest.drop(['Flag'], axis=1)

    print(f'Before feature selection: Xtrain shape {xtrain.shape}, Ytrain shape {ytrain.shape}, '
          f'Xtest shape {xtest.shape}, Ytest shape {ytest.shape}')

    xtrain_cat, xtrain_num = split_categorical_numerical(xtrain)
    cat_cols_select = select_categorical_columns(xtrain_cat, ytrain)
    num_cols_select = select_numerical_columns(xtrain_num, ytrain)

    xtrain = pd.concat([xtrain[cat_cols_select], xtrain[num_cols_select]], axis=1)
    xtest = xtest[list(xtrain.columns)]

    filter_dir = os.path.join(outdir, isotype, FILTER_DIR)
    os.makedirs(filter_dir, exist_ok=True)
    xtrain.to_csv(os.path.join(filter_dir, f'{samplename}_select_Xtrain_all.csv'), sep='\t', index=False)
    xtest.to_csv(os.path.join(filter_dir, f'{samplename}_select_Xtest_all.csv'), sep='\t', index=False)

    print(f'After feature selection: Xtrain shape {xtrain.shape}, Ytrain shape {ytrain.shape}, '
          f'Xtest shape {xtest.shape}, Ytest shape {ytest.shape}')


if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        main(samplename, outdir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype")
