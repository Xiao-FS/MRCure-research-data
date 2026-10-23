import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

DEFAULT_FEATURE_DIR = 'featuresCreation'

CATEGORY_COLUMNS: List[str] = [
    'base_loc_-4', 'base_loc_-3', 'base_loc_-2', 'base_loc_-1', 'base_loc_1',
    'base_loc_2', 'base_loc_3', 'base_loc_4', 'ref_base', 'mut_base', 'Region',
    'ref_base_f1', 'ref_base_r1', 'PosType', 'MutType',
]

CROSS_PAIR_COLUMNS: List[str] = ['ref_base', 'mut_base']

NON_FEATURE_COLUMNS: Tuple[str, ...] = ('cons_id',)

MIXALL_FILE = 'all_Xtrain_cat_Features.csv'
XTRAIN_FILE = 'Xtrain_CreateFeatures.csv'
XTEST_FILE = 'Xtest_CreateFeatures.csv'
TRAIN_OUTPUT_FILE = 'train_CreateFeatures_OE.csv'
TEST_OUTPUT_FILE = 'test_CreateFeatures_OE.csv'


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    end_mem = df.memory_usage().sum() / 1024 ** 2
    if verbose:
        print(f'Mem. usage decreased to {end_mem:.2f} Mb ({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')
    return df
def _column_sort_key(col: str) -> str:
    if len(col) == 3 and col[1] == '>' and col[0] in 'ACGT' and col[2] in 'ACGT':
        return f'ref_mut__{col[0]}*{col[2]}'
    return col

def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(sparse_output=False)
    except TypeError:
        return OneHotEncoder(sparse=False)


def _get_feature_names(encoder: OneHotEncoder, columns: List[str]) -> List[str]:
    if hasattr(encoder, 'get_feature_names'):
        return list(encoder.get_feature_names(columns))
    return [f'x0_{cat}' for cat in encoder.categories_[0]]


def ordinal_encode(reference: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    encoder = OrdinalEncoder()
    encoder.fit(reference)
    encoded = encoder.transform(target)
    return pd.DataFrame(encoded, columns=CATEGORY_COLUMNS)


def build_cross_features(reference: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    ref = reference.copy()
    tgt = target.copy()
    ref.columns = [col + '_' for col in ref.columns]
    tgt.columns = [col + '_' for col in tgt.columns]
    cols = list(ref.columns)

    new_col = f'{cols[0]}{cols[1]}'
    ref[new_col] = ref[cols[0]] + '*' + ref[cols[1]]
    tgt[new_col] = tgt[cols[0]] + '*' + tgt[cols[1]]

    encoder = _make_one_hot_encoder()
    encoder.fit(ref[[new_col]])
    one_hot = encoder.transform(tgt[[new_col]])

    feature_names = _get_feature_names(encoder, [new_col])
    feature_names = [name.replace('x0_', '').replace('_base', '') for name in feature_names]
    feature_names = [name.replace('ref_mut__', '') for name in feature_names]
    feature_names = [name.replace('*', '>') for name in feature_names]
    return pd.DataFrame(one_hot, columns=feature_names)


def load_inputs(samplename: str, outdir: str, isotype: str,
                feature_dir: str = DEFAULT_FEATURE_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {
        'all_train': os.path.join(outdir, 'mixall_from_ori', isotype, MIXALL_FILE),
        'xtrain': os.path.join(outdir, samplename, isotype, feature_dir, XTRAIN_FILE),
        'xtest': os.path.join(outdir, samplename, isotype, feature_dir, XTEST_FILE),
    }
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")

    all_train = pd.read_csv(paths['all_train'], sep='\t')
    xtrain = pd.read_csv(paths['xtrain'], sep='\t')
    xtest = pd.read_csv(paths['xtest'], sep='\t')
    return all_train, xtrain, xtest


def main(samplename: str, outdir: str, isotype: str,
         feature_dir: str = DEFAULT_FEATURE_DIR) -> None:
    all_train, xtrain, xtest = load_inputs(samplename, outdir, isotype, feature_dir)

    cross_reference = all_train[CROSS_PAIR_COLUMNS]
    xtrain_cross = build_cross_features(cross_reference, xtrain[CROSS_PAIR_COLUMNS])
    xtest_cross = build_cross_features(cross_reference, xtest[CROSS_PAIR_COLUMNS])

    numeric_cols = [c for c in xtrain.columns
                    if c not in CATEGORY_COLUMNS and c not in NON_FEATURE_COLUMNS]

    x_train_oe = ordinal_encode(all_train[CATEGORY_COLUMNS], xtrain[CATEGORY_COLUMNS])
    x_test_oe = ordinal_encode(all_train[CATEGORY_COLUMNS], xtest[CATEGORY_COLUMNS])

    train_out = pd.concat([xtrain[numeric_cols], x_train_oe, xtrain_cross], axis=1)
    test_out = pd.concat([xtest[numeric_cols], x_test_oe, xtest_cross], axis=1)

    #new_columns = sorted(list(train_out.columns))
    new_columns = sorted(train_out.columns, key=_column_sort_key)
    train_out = train_out[new_columns]
    test_out = test_out[new_columns]

    train_out = reduce_mem_usage(train_out, verbose=True)
    test_out = reduce_mem_usage(test_out, verbose=True)

    output_dir = os.path.join(outdir, samplename, isotype, feature_dir)
    os.makedirs(output_dir, exist_ok=True)
    train_out.to_csv(os.path.join(output_dir, TRAIN_OUTPUT_FILE), sep='\t', index=False)
    test_out.to_csv(os.path.join(output_dir, TEST_OUTPUT_FILE), sep='\t', index=False)

    print('all_train_con_OE2', train_out.shape)
    print('all_test_con_OE2', test_out.shape)


if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        main(samplename, outdir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype")
