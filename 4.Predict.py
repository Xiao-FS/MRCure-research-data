#YAY
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier as RFC
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

RANDOM_SEED = 2046

DEFAULT_FEATURE_DIR = 'featuresCreation'

TRAIN_INPUT_FILE = 'train_CreateFeatures_OE.csv'
TEST_INPUT_FILE = 'test_CreateFeatures_OE.csv'

METRICS_HEADER = ["samplename", "isotype", "state", "TN", "FP", "FN", "TP",
                  "ACC", "SN", "SP", "F1", "S_MCC", "AUC"]

SUPPORTED_MODELS: Tuple[str, ...] = ('XGB', 'CAB', 'LGB', 'RF')

def _fit_with_timing(build_and_fit):
    start = time.time()
    model = build_and_fit()
    return model, (time.time() - start) / 60

def train_random_forest(xtrain: pd.DataFrame, ytrain: pd.DataFrame,
                        params: Dict[str, float]) -> Tuple[Any, float]:
    def build_and_fit():
        model = RFC(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            max_features=params["max_features"],
            min_impurity_decrease=params["min_impurity_decrease"],
            random_state=RANDOM_SEED,
            verbose=True,
            n_jobs=-1,
        )
        model.fit(xtrain, ytrain.values.ravel())
        return model
    return _fit_with_timing(build_and_fit)

def train_xgboost(xtrain: pd.DataFrame, ytrain: pd.DataFrame,
                  xtest: pd.DataFrame, ytest: pd.DataFrame,
                  params: Dict[str, float]) -> Tuple[Any, float]:
    train_data = xgb.DMatrix(xtrain, ytrain)
    test_data = xgb.DMatrix(xtest, ytest)

    def build_and_fit():
        return xgb.train(
            params=params,
            dtrain=train_data,
            evals=[(train_data, 'Train'), (test_data, 'Valid')],
            early_stopping_rounds=20,
            verbose_eval=100,
            num_boost_round=int(params['num_boost_round']),
        )
    return _fit_with_timing(build_and_fit)

def train_catboost(xtrain: pd.DataFrame, ytrain: pd.DataFrame,
                   xtest: pd.DataFrame, ytest: pd.DataFrame,
                   params: Dict[str, float]) -> Tuple[Any, float]:
    def build_and_fit():
        model = CatBoostClassifier(
            one_hot_max_size=10,
            use_best_model=True,
            eval_metric="AUC",
            random_seed=RANDOM_SEED,
            iterations=int(params['iterations']),
            max_depth=int(params['max_depth']),
            learning_rate=params['learning_rate'],
            l2_leaf_reg=params['l2_leaf_reg'],
            early_stopping_rounds=50,
        )
        model.fit(xtrain, ytrain.values.ravel(), eval_set=(xtest, ytest))
        return model
    return _fit_with_timing(build_and_fit)

def train_lightgbm(xtrain: pd.DataFrame, ytrain: pd.DataFrame,
                   xtest: pd.DataFrame, ytest: pd.DataFrame,
                   params: Dict[str, float]) -> Tuple[Any, float]:
    train_data = lgb.Dataset(xtrain, ytrain)
    lgb_eval = lgb.Dataset(xtest, ytest, reference=train_data)

    def build_and_fit():
        return lgb.train(
            params=params,
            train_set=train_data,
            num_boost_round=int(params['num_boost_round']),
            valid_sets=[lgb_eval],
            early_stopping_rounds=20,
        )
    return _fit_with_timing(build_and_fit)

def calculate_metrics(samplename: str, isotype: str, state: str,
                      gt: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> List[Any]:
    confusion = confusion_matrix(gt, pred)
    tn, fp, fn, tp = confusion.ravel()
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0
    auc = roc_auc_score(gt, prob)
    mcc = matthews_corrcoef(gt, pred)

    return [
        samplename, isotype, state, tn, fp, fn, tp,
        f"{accuracy:.4f}", f"{recall:.4f}", f"{specificity:.4f}", f"{f1:.4f}", f"{mcc:.4f}", f"{auc:.4f}"
    ]

def _predict(model_name: str, model: Any, x: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    if model_name == 'XGB':
        prob = model.predict(xgb.DMatrix(x))
        return (prob > 0.5).astype(int), prob
    if model_name in ['CAB', 'RF']:
        return model.predict(x), model.predict_proba(x)[:, 1]
    if model_name == 'LGB':
        prob = model.predict(x)
        return (prob > 0.5).astype(int), prob
    raise ValueError(f"Unsupported model: {model_name}")

def save_predict_result(model: Any, model_name: str,
                        xtrain: pd.DataFrame, ytrain: pd.DataFrame,
                        xtest: pd.DataFrame, ytest: pd.DataFrame,
                        outdir: str, samplename: str, isotype: str,
                        features_num: int) -> None:
    ypred_test, prob_test = _predict(model_name, model, xtest)
    ypred_train, prob_train = _predict(model_name, model, xtrain)

    test_result = calculate_metrics(samplename, isotype, 'test', ytest.values.ravel(), ypred_test, prob_test)
    train_result = calculate_metrics(samplename, isotype, 'train', ytrain.values.ravel(), ypred_train, prob_train)

    output_file = os.path.join(outdir, samplename, isotype, f"{model_name}_{features_num}.metrics.txt")
    with open(output_file, 'w') as f:
        f.write('\t'.join(map(str, METRICS_HEADER)) + '\n')
        f.write('\t'.join(map(str, test_result)) + '\n')
        f.write('\t'.join(map(str, train_result)) + '\n')

def save_model(outdir: str, model: Any, samplename: str, isotype: str,
               model_name: str, features_num: int) -> None:
    dump(model, os.path.join(outdir, f"{samplename}_{isotype}_{model_name}_{features_num}.joblib"))

def load_inputs(outdir: str, samplename: str, isotype: str, retained_columns: List[str],
                feature_dir: str = DEFAULT_FEATURE_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    paths = {
        'train': os.path.join(outdir, samplename, isotype, feature_dir, TRAIN_INPUT_FILE),
        'test': os.path.join(outdir, samplename, isotype, feature_dir, TEST_INPUT_FILE),
    }
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")

    xtrain = pd.read_csv(paths['train'], sep='\t', usecols=retained_columns)
    xtest = pd.read_csv(paths['test'], sep='\t', usecols=retained_columns)
    return xtrain, xtest

def main(outdir: str, samplename: str, isotype: str, model_name: str,
         params_value_xgb: Dict[str, float], params_value_lgb: Dict[str, float],
         params_value_cab: Dict[str, float], params_value_rf: Dict[str, float],
         features_num: int, retained_columns: List[str],
         feature_dir: str = DEFAULT_FEATURE_DIR) -> None:
    xtrain, xtest = load_inputs(outdir, samplename, isotype, retained_columns, feature_dir)

    ytrain = xtrain[['Flag']]
    xtrain = xtrain.drop(['Flag'], axis=1)
    ytest = xtest[['Flag']]
    xtest = xtest.drop(['Flag'], axis=1)

    print(f"Xtrain shape: {xtrain.shape}, Ytrain shape: {ytrain.shape}")

    os.makedirs(os.path.join(outdir, samplename, isotype), exist_ok=True)

    if model_name == 'XGB':
        model, _ = train_xgboost(xtrain, ytrain, xtest, ytest, params_value_xgb)
    elif model_name == 'CAB':
        model, _ = train_catboost(xtrain, ytrain, xtest, ytest, params_value_cab)
    elif model_name == 'LGB':
        model, _ = train_lightgbm(xtrain, ytrain, xtest, ytest, params_value_lgb)
    elif model_name == 'RF':
        model, _ = train_random_forest(xtrain, ytrain, params_value_rf)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    save_predict_result(model, model_name, xtrain, ytrain, xtest, ytest,
                        outdir, samplename, isotype, features_num)
    save_model(outdir, model, samplename, isotype, model_name, features_num)

ISOTYPE_PARAMS: Dict[str, Dict[str, Any]] = {
    'IgM': {
        'features_num': 86,
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'tilt_loc_23', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'T>C', 'Region', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'tilt_loc_-3-2', 'G>C', 'A>G', 'C>G', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'MutType', 'rise_loc_-10', 'A>C', 'mut_base', 'T>A', 'base_loc_1', 'C>A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_34', 'tilt_loc_01', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'twist_loc_12', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'Flag']
,
        'params_value_xgb': {
            'colsample_bynode': 0.9, 'colsample_bytree': 0.5, 'gamma': 2.7380, 'lambda': 3.0,
            'learning_rate': 0.0483, 'max_depth': 20, 'min_child_weight': 0.4, 'num_boost_round': 600.0,
            'reg_alpha': 0, 'reg_lambda': 3.1727
        },
        'params_value_lgb': {
            'bagging_fraction': 0.9840280082697932, 'bagging_freq': 5, 'feature_fraction': 0.5701808274026947,
            'learning_rate': 0.10582034296284634, 'max_depth': 38, 'min_child_samples': 85,
            'num_boost_round': 730, 'num_leaves': 335, 'reg_alpha': 3, 'reg_lambda': 7.969573919561542
        },
        'params_value_cab': {
            'iterations': 14500.0, 'l2_leaf_reg': 5.133874656261108, 'learning_rate': 0.010150762053261611,
            'max_depth': 10.0
        },
        'params_value_rf': {
            'max_depth': 20.0, 'max_features': 0.3, 'min_impurity_decrease': 0.0, 'n_estimators': 550.0
        }
    },
    'IgD': {
        'features_num': 84,
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'Region', 'T>C', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'ref_GG', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'G>C', 'A>G', 'C>G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 'mut_base', 'T>A', 'A>C', 'base_loc_1', 'C>A', 'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'mut_TT', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'Flag'],
        'params_value_xgb': {
            'colsample_bynode': 0.9, 'colsample_bytree': 0.5, 'gamma': 2.7380, 'lambda': 3.0,
            'learning_rate': 0.0483, 'max_depth': 20, 'min_child_weight': 0.4, 'num_boost_round': 600.0,
            'reg_alpha': 0, 'reg_lambda': 3.1727
        },
        'params_value_lgb': {
            'bagging_fraction': 0.9994, 'bagging_freq': 2, 'feature_fraction': 0.6112, 'learning_rate': 0.1051,
            'max_depth': 28, 'min_child_samples': 75, 'num_leaves': 290, 'reg_alpha': 6, 'reg_lambda': 5.5326,
            'num_boost_round': 750
        },
        'params_value_cab': {
            'max_depth': 6.0, 'iterations': 35000.0, 'l2_leaf_reg': 6.944, 'learning_rate': 0.0279
        },
        'params_value_rf': {
            'max_depth': 20.0, 'max_features': 0.3, 'min_impurity_decrease': 0.0, 'n_estimators': 550.0
        }
    },
    'IgE': {
        'features_num': 62,
        'retained_columns':['num_baseG_loc_-2to2', 'C>G', 'mut_GG', 'base_loc_-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'ref_GG', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'FR1-FR3_SHM', 'mut_base', 'ref_TT', 'query_pos_r', 'base_loc_2', 'MutType', 'rise_loc_-10', 'ref_pos', 'num_baseCG_loc_-4to4', 'T>A', 'A>C', 'num_baseT_loc_-2to2', 'ref_base_f1', 'segment_SHM', 'num_baseG_loc_-4to4', 'FR1-FR3_SHM_rate', 'ref_CC', 'base_loc_1', 'C>A', 'num_baseA_loc_-4to4', 'slide_loc_23', 'base_loc_-4', 'num_baseCG_loc_-1to1', 'ref_base', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'ref_AA', 'G>T', 'C>T', 'FR1-FR3_len', 'ref_base_r1', 'Region', 'T>C', 'num_baseT_loc_-4to4', 'mut_CC', 'A>G', 'G>C', 'mut_TT', 'shift_loc_01', 'base_loc_3', 'rise_loc_12', 'num_baseT_loc_-1to1', 'A>T', 'num_baseC_loc_-2to2', 'G>A', 'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f', 'Flag']
,
        'params_value_xgb': {
            'colsample_bynode': 0.9, 'colsample_bytree': 0.5, 'gamma': 2.7380, 'lambda': 3.0,
            'learning_rate': 0.0483, 'max_depth': 20, 'min_child_weight': 0.4, 'num_boost_round': 600.0,
            'reg_alpha': 0, 'reg_lambda': 3.1727
        },
        'params_value_lgb': {
            'bagging_fraction': 0.9634183686671071, 'bagging_freq': 2, 'feature_fraction': 0.5385856883794864,
            'learning_rate': 0.10853456095420637, 'max_depth': 36, 'min_child_samples': 75,
            'num_boost_round': 630, 'num_leaves': 280, 'reg_alpha': 1, 'reg_lambda': 6.384443621802548
        },
        'params_value_cab': {
            'iterations': 17200.0, 'l2_leaf_reg': 3.7911362192171425, 'learning_rate': 0.008514978960248484,
            'max_depth': 7.0
        },
        'params_value_rf': {
            'max_depth': 20.0, 'max_features': 0.3, 'min_impurity_decrease': 0.0, 'n_estimators': 550.0
        }
    },
    'IgG': {
        'features_num': 86,
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'Region', 'T>C', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'query_pos_r', 'slide_loc_-4-3', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-1to1', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'G>C', 'A>G', 'C>G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 'mut_base', 'T>A', 'A>C', 'base_loc_1', 'C>A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'ref_TT', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'num_baseT_loc_-1to1', 'shift_loc_-4-3', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'roll_loc_01', 'Flag'],
        'params_value_xgb': {
            'colsample_bynode': 0.9, 'colsample_bytree': 0.5, 'gamma': 2.7380, 'lambda': 3.0,
            'learning_rate': 0.0483, 'max_depth': 20, 'min_child_weight': 0.4, 'num_boost_round': 600.0,
            'reg_alpha': 0, 'reg_lambda': 3.1727
        },
        'params_value_lgb': {
            'bagging_fraction': 0.9994, 'bagging_freq': 2, 'feature_fraction': 0.6112, 'learning_rate': 0.1051,
            'max_depth': 28, 'min_child_samples': 75, 'num_leaves': 290, 'reg_alpha': 6, 'reg_lambda': 5.5326,
            'num_boost_round': 750
        },
        'params_value_cab': {
            'max_depth': 6.0, 'iterations': 35000.0, 'l2_leaf_reg': 6.944, 'learning_rate': 0.0279
        },
        'params_value_rf': {
            'max_depth': 20.0, 'max_features': 0.3, 'min_impurity_decrease': 0.0, 'n_estimators': 550.0
        }
    },
    'IgA': {
        'features_num': 76,
        'retained_columns': ['num_baseG_loc_-2to2', 'C>G', 'base_loc_-2', 'G>A', 'slide_loc_34', 'rise_loc_-2-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'base_loc_-1', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'slide_loc_12', 'FR1-FR3_SHM', 'shift_loc_12', 'query_pos_r', 'slide_loc_01', 'base_loc_2', 'slide_loc_-4-3', 'rise_loc_-10', 'MutType', 'ref_pos', 'num_baseCG_loc_-4to4', 'mut_base', 'base_loc_4', 'num_baseT_loc_-2to2', 'A>C', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'T>A', 'rise_loc_34', 'C>A', 'slide_loc_23', 'ref_base_f1', 'base_loc_1', 'num_baseCG_loc_-1to1', 'FR1-FR3_SHM_rate', 'ref_base', 'num_baseA_loc_-1to1', 'base_loc_-4', 'shift_loc_-2-1', 'shift_loc_-3-2', 'query_pos_rate', 'T>G', 'num_baseA_loc_-4to4', 'G>T', 'shift_loc_-10', 'C>T', 'FR1-FR3_len', 'ref_base_r1', 'rise_loc_23', 'tilt_loc_12', 'T>C', 'Region', 'num_baseT_loc_-4to4', 'mut_CC', 'rise_loc_-4-3', 'G>C', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_01', 'num_baseT_loc_-1to1', 'A>T', 'shift_loc_23', 'num_baseC_loc_-2to2', 'rise_loc_-3-2', 'A>G', 'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f', 'Flag']
,
        'params_value_xgb': {
            'colsample_bynode': 0.9, 'colsample_bytree': 0.5, 'gamma': 2.7380, 'lambda': 3.0,
            'learning_rate': 0.0483, 'max_depth': 20, 'min_child_weight': 0.4, 'num_boost_round': 600.0,
            'reg_alpha': 0, 'reg_lambda': 3.1727
        },
        'params_value_lgb': {
            'bagging_fraction': 0.9869559463987806, 'bagging_freq': 6, 'feature_fraction': 0.5293093200503896,
            'learning_rate': 0.10055857667706984, 'max_depth': 30, 'min_child_samples': 140,
            'num_boost_round': 790, 'num_leaves': 295, 'reg_alpha': 6, 'reg_lambda': 3.0186612547646545
        },
        'params_value_cab': {
            'iterations': 18000.0, 'l2_leaf_reg': 3.5164624941074227, 'learning_rate': 0.010123644105716412,
            'max_depth': 9.0
        },
        'params_value_rf': {
            'max_depth': 20.0, 'max_features': 0.3, 'min_impurity_decrease': 0.0, 'n_estimators': 550.0
        }
    }
}

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        model_name = sys.argv[4]

        new_features = 'featuresCreation'
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {model_name} (choose from {SUPPORTED_MODELS})")
        if isotype not in ISOTYPE_PARAMS:
            raise ValueError(f"Unsupported isotype: {isotype}")

        params = ISOTYPE_PARAMS[isotype]
        main(outdir, samplename, isotype, model_name,
             params['params_value_xgb'], params['params_value_lgb'],
             params['params_value_cab'], params['params_value_rf'],
             params['features_num'], params['retained_columns'])
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype, model_name")
