import sys
import os
import pandas as pd
import numpy as np
import random
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from typing import List, Tuple, Union

def distinguish_features(xtrain: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separate categorical and numerical features based on unique value counts."""
    columns = list(xtrain.columns)
    columns_cat = [col for col in columns if len(np.unique(xtrain[col])) <= 10]
    columns_num = [col for col in columns if col not in columns_cat]
    return xtrain[columns_cat], xtrain[columns_num]

def chi2_cat_test(xtrain_cat: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    """Select categorical features with chi-squared p-value < 0.01."""
    try:
        chi2_p = chi2(xtrain_cat, ytrain)[1]
        return [colname for p_value, colname in zip(chi2_p, xtrain_cat.columns) if p_value < 0.01]
    except Exception as e:
        raise ValueError(f"Error in chi-squared test: {str(e)}")

def mi_cat_num_test(xtrain: pd.DataFrame, ytrain: pd.DataFrame, cat_or_num: str) -> List[str]:
    """Select features with mutual information above 0.1 * mean threshold."""
    try:
        is_categorical = cat_or_num == 'cat'
        mi = mutual_info_classif(xtrain, ytrain, discrete_features=is_categorical, random_state=2046)
        mi_threshold = mi.mean() * 0.1
        return [colname for mi_value, colname in zip(mi, xtrain.columns) if mi_value > mi_threshold]
    except Exception as e:
        raise ValueError(f"Error in mutual information test: {str(e)}")

def get_cat_cols(xtrain_cat: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    """Select categorical features passing both chi-squared and mutual information tests."""
    chi2_cat_cols = chi2_cat_test(xtrain_cat, ytrain)
    mi_cat_cols = mi_cat_num_test(xtrain_cat, ytrain, 'cat')
    return sorted(list(set(chi2_cat_cols) & set(mi_cat_cols)))

def f_classif_num_test(xtrain_num: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    """Select numerical features with F-classif p-value < 0.01."""
    try:
        f_classif_p = f_classif(xtrain_num, ytrain)[1]
        return [colname for p_value, colname in zip(f_classif_p, xtrain_num.columns) if p_value < 0.01]
    except Exception as e:
        raise ValueError(f"Error in F-classif test: {str(e)}")

def get_num_cols(xtrain_num: pd.DataFrame, ytrain: pd.DataFrame) -> List[str]:
    """Select numerical features passing both F-classif and mutual information tests."""
    f_classif_cols = f_classif_num_test(xtrain_num, ytrain)
    mi_num_cols = mi_cat_num_test(xtrain_num, ytrain, 'num')
    return sorted(list(set(f_classif_cols) & set(mi_num_cols)))

def main(samplename: str, outdir: str, isotype: str) -> None:
    """Process input data, perform feature selection, and save filtered feature files."""
    new_features = 'featuresCreation'
    try:
        xtrain = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/train_CreateFeatures_OE.csv", sep='\t')
        ytrain = xtrain[['Flag']]
        xtrain = xtrain.drop(['Flag'], axis=1)
        
        xtest = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/test_CreateFeatures_OE.csv", sep='\t')
        ytest = xtest[['Flag']]
        xtest = xtest.drop(['Flag'], axis=1)
        
        print(f'Before feature selection: Xtrain shape {xtrain.shape}, Ytrain shape {ytrain.shape}, '
              f'Xtest shape {xtest.shape}, Ytest shape {ytest.shape}')

        xtrain_cat, xtrain_num = distinguish_features(xtrain)
        cat_cols_select = get_cat_cols(xtrain_cat, ytrain)
        num_cols_select = get_num_cols(xtrain_num, ytrain)
        
        xtrain = pd.concat([xtrain[cat_cols_select], xtrain[num_cols_select]], axis=1)
        xtest = xtest[list(xtrain.columns)]

        filter_dir = os.path.join(outdir, isotype, 'filter')
        os.makedirs(filter_dir, exist_ok=True)
        xtrain.to_csv(f'{filter_dir}/{samplename}_select_Xtrain_all.csv', sep='\t', index=False)
        xtest.to_csv(f'{filter_dir}/{samplename}_select_Xtest_all.csv', sep='\t', index=False)
        
        print(f'After feature selection: Xtrain shape {xtrain.shape}, Ytrain shape {ytrain.shape}, '
              f'Xtest shape {xtest.shape}, Ytest shape {ytest.shape}')
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Input file not found: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error in main function: {str(e)}")

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        main(samplename, outdir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype")
    # samplename = 'BCR-Donor10-Pre_VAX1'
    # outdir = '/share/home/xiaofanshu/project/zebrafish_mut_machine_l/231206_human_retain'
    # isotype = 'IgA'
    # main(samplename, outdir, isotype)
