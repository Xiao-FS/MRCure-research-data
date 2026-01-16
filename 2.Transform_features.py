import sys
import os
import pandas as pd
import numpy as np
import random
from collections import Counter
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from typing import Dict, List, Tuple, Union

def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Optimize memory usage by converting numeric columns to smaller dtypes."""
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024**2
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
    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        print(f'Mem. usage decreased to {end_mem:.2f} Mb ({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')
    return df

def produce_oe_data(cat_xtrain: pd.DataFrame, cat_xtest: pd.DataFrame, category_cols: List[str]) -> pd.DataFrame:
    """Apply ordinal encoding to categorical columns of training and test data."""
    try:
        ord_enc = OrdinalEncoder()
        ord_enc.fit(cat_xtrain)
        x_test_oe = pd.DataFrame(ord_enc.transform(cat_xtest), columns=category_cols)
        return x_test_oe
    except Exception as e:
        raise ValueError(f"Error in ordinal encoding: {str(e)}")

def get_two_se_cross_features(all_train: pd.DataFrame, xtest: pd.DataFrame) -> pd.DataFrame:
    """Generate one-hot encoded cross-features by combining ref_base and mut_base."""
    try:
        all_train = all_train.copy()
        xtest = xtest.copy()
        all_train.columns = [col + '_' for col in all_train.columns]
        xtest.columns = [col + '_' for col in xtest.columns]
        cols = list(all_train.columns)

        new_col = f'{cols[0]}{cols[1]}'
        all_train[new_col] = all_train[cols[0]] + '*' + all_train[cols[1]]
        xtest[new_col] = xtest[cols[0]] + '*' + xtest[cols[1]]

        one_hot_cols = [new_col]
        enc = OneHotEncoder(sparse=False)
        enc.fit(all_train[one_hot_cols])
        test_one_hot = enc.transform(xtest[one_hot_cols])

        feature_names = enc.get_feature_names(one_hot_cols)
        feature_names = [name.replace('x0', '').replace('_base', '') for name in feature_names]
        feature_names = [name.replace('ref_mut__', '') for name in feature_names]
        feature_names = [name.replace('*', '>') for name in feature_names]
        return pd.DataFrame(test_one_hot, columns=feature_names)
    except Exception as e:
        raise ValueError(f"Error in generating cross-features: {str(e)}")

def main(samplename: str, outdir: str, isotype: str) -> None:
    """Process input data to generate ordinal-encoded and one-hot encoded feature files."""
    new_features = 'featuresCreation'
    try:
        all_train = pd.read_csv(f'{outdir}/mixall_from_ori/{isotype}/all_Xtrain_cat_Features.csv', sep='\t')
        xtrain = pd.read_csv(f'{outdir}/{samplename}/{isotype}/{new_features}/Xtrain_CreateFeatures.csv', sep='\t')
        xtest = pd.read_csv(f'{outdir}/{samplename}/{isotype}/{new_features}/Xtest_CreateFeatures.csv', sep='\t')
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Input file not found: {str(e)}")

    all_train_cross = all_train[['ref_base', 'mut_base']]
    xtrain_cross = xtrain[['ref_base', 'mut_base']]
    xtrain_cross2 = get_two_se_cross_features(all_train_cross, xtrain_cross)

    all_train_cross = all_train[['ref_base', 'mut_base']]
    xtest_cross = xtest[['ref_base', 'mut_base']]
    xtest_cross2 = get_two_se_cross_features(all_train_cross, xtest_cross)

    category_cols = ['base_loc_-4', 'base_loc_-3', 'base_loc_-2', 'base_loc_-1', 'base_loc_1',
                     'base_loc_2', 'base_loc_3', 'base_loc_4', 'ref_base', 'mut_base', 'Region',
                     'ref_base_f1', 'ref_base_r1', 'PosType', 'MutType']
    numeric_cols = list(set(xtrain.columns) - set(category_cols) - set(['cons_id']))

    cat_all_train = all_train[category_cols]
    cat_xtrain = xtrain[category_cols]
    cat_xtest = xtest[category_cols]

    x_train_oe = produce_oe_data(cat_all_train, cat_xtrain, category_cols)
    x_test_oe = produce_oe_data(cat_all_train, cat_xtest, category_cols)

    all_train_con_oe = pd.concat([xtrain[numeric_cols], x_train_oe, xtrain_cross2], axis=1)
    all_test_con_oe = pd.concat([xtest[numeric_cols], x_test_oe, xtest_cross2], axis=1)

    new_columns = sorted(list(all_train_con_oe.columns))
    all_train_con_oe = all_train_con_oe[new_columns]
    all_test_con_oe = all_test_con_oe[new_columns]

    all_train_con_oe2 = reduce_mem_usage(all_train_con_oe, verbose=True)
    all_test_con_oe2 = reduce_mem_usage(all_test_con_oe, verbose=True)

    output_dir = f'{outdir}/{samplename}/{isotype}/{new_features}'
    all_train_con_oe2.to_csv(f'{output_dir}/train_CreateFeatures_OE_test.csv', sep='\t', index=False)
    all_test_con_oe2.to_csv(f'{output_dir}/test_CreateFeatures_OE_test.csv', sep='\t', index=False)

    print('all_train_con_OE2', all_train_con_oe2.shape)
    print('all_test_con_OE2', all_test_con_oe2.shape)

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        main(samplename, outdir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype")
    #samplename = 'BCR-Donor10-Pre_VAX1'
    #outdir = '/share/home/xiaofanshu/project/zebrafish_mut_machine_l/231206_human_retain'
    #isotype = 'IgA'
    #main(samplename, outdir, isotype)

