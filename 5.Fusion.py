
import csv
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import load
import xgboost as xgb
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score

DEFAULT_FEATURE_DIR = 'featuresCreation'

TRAIN_INPUT_FILE = 'train_CreateFeatures_OE.csv'
TEST_INPUT_FILE = 'test_CreateFeatures_OE.csv'

BASE_MODELS: Tuple[str, ...] = ('LGB', 'CAB', 'RF')

MODEL_COMBINATIONS: Tuple[Tuple[str, ...], ...] = (
    ('LGB', 'CAB'),
    ('LGB', 'RF'),
    ('CAB', 'RF'),
    ('LGB', 'CAB', 'RF'),
)

def load_model(outdir: str, samplename: str, isotype: str,
               model_name: str, features_num: int) -> Any:
    path = os.path.join(outdir, f"{samplename}_{isotype}_{model_name}_{features_num}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return load(path)

def predict_all(model_name: str, model: Any, xtrain: pd.DataFrame,
                xtest: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if model_name == 'XGB':
        prob_test = model.predict(xgb.DMatrix(xtest))
        pred_test = prob_test.copy()
        pred_test[prob_test > 0.5] = 1
        pred_test[pred_test != 1] = 0

        prob_train = model.predict(xgb.DMatrix(xtrain))
        pred_train = prob_train.copy()
        pred_train[prob_train > 0.5] = 1
        pred_train[pred_train != 1] = 0
    elif model_name in ('CAB', 'RF'):
        pred_test = model.predict(xtest)
        prob_test = model.predict_proba(xtest)[:, 1]
        pred_train = model.predict(xtrain)
        prob_train = model.predict_proba(xtrain)[:, 1]
    elif model_name == 'LGB':
        prob_test = model.predict(xtest)
        pred_test = prob_test.copy()
        pred_test[prob_test > 0.5] = 1
        pred_test[pred_test != 1] = 0

        prob_train = model.predict(xtrain)
        pred_train = prob_train.copy()
        pred_train[prob_train > 0.5] = 1
        pred_train[pred_train != 1] = 0
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return (pd.DataFrame(prob_test), pd.DataFrame(pred_test),
            pd.DataFrame(prob_train), pd.DataFrame(pred_train))

def calculate_metrics_no_auc(samplename: str, isotype: str, state: str,
                             gt: np.ndarray, pred: np.ndarray) -> List[Any]:
    confusion = confusion_matrix(gt, pred)
    TN = confusion[0, 0]
    FP = confusion[0, 1]
    FN = confusion[1, 0]
    TP = confusion[1, 1]

    SN = TP / float(TP + FN)
    Recall = SN
    SP = TN / float(TN + FP)
    ACC = (TP + TN) / float(TP + TN + FP + FN)
    Precision = TP / (TP + FP)
    F1 = 2 * Recall * Precision / (Recall + Precision)
    MCC = matthews_corrcoef(gt, pred)

    temp1 = [samplename, isotype, state, TN, FP, FN, TP,
             "{:.4f}".format(ACC), "{:.4f}".format(SN), "{:.4f}".format(SP),
             "{:.4f}".format(F1), "{:.4f}".format(MCC)]
    print(temp1)
    return temp1

def calculate_metrics(samplename: str, isotype: str, state: str,
                      gt: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> List[Any]:
    confusion = confusion_matrix(gt, pred)
    TN = confusion[0, 0]
    FP = confusion[0, 1]
    FN = confusion[1, 0]
    TP = confusion[1, 1]

    SN = TP / float(TP + FN)
    Recall = SN
    SP = TN / float(TN + FP)
    ACC = (TP + TN) / float(TP + TN + FP + FN)
    Precision = TP / (TP + FP)
    F1 = 2 * Recall * Precision / (Recall + Precision)
    MCC = matthews_corrcoef(gt, pred)
    AUC = roc_auc_score(gt, prob)

    temp1 = [samplename, isotype, state, TN, FP, FN, TP,
             "{:.4f}".format(ACC), "{:.4f}".format(SN), "{:.4f}".format(SP),
             "{:.4f}".format(F1), "{:.4f}".format(MCC), "{:.4f}".format(AUC)]
    print(temp1)
    return temp1

def voting_soft_hard(models: Sequence[Any], model_names: Sequence[str],
                     xtrain: pd.DataFrame, xtest: pd.DataFrame,
                     ytrain: pd.DataFrame, ytest: pd.DataFrame,
                     outdir: str, samplename: str, isotype: str,
                     features_num: int) -> None:
    n_models = len(models)

    pro_test_sum = pd.DataFrame(np.zeros(xtest.shape[0]))
    pred_test_sum = pd.DataFrame(np.zeros(xtest.shape[0]))
    pro_train_sum = pd.DataFrame(np.zeros(xtrain.shape[0]))
    pred_train_sum = pd.DataFrame(np.zeros(xtrain.shape[0]))

    for model, name in zip(models, model_names):
        prob_test, pred_test, prob_train, pred_train = predict_all(name, model, xtrain, xtest)
        pro_test_sum = pro_test_sum + prob_test
        pred_test_sum = pred_test_sum + pred_test
        pro_train_sum = pro_train_sum + prob_train
        pred_train_sum = pred_train_sum + pred_train

    voting_soft_test = ((pro_test_sum / n_models) > 0.5) * 1
    voting_soft_train = ((pro_train_sum / n_models) > 0.5) * 1
    pro_voting_soft_test = pro_test_sum / n_models
    pro_voting_soft_train = pro_train_sum / n_models

    voting_hard_test = ((pred_test_sum / n_models) > 0.5) * 1
    voting_hard_train = ((pred_train_sum / n_models) > 0.5) * 1

    model_name_all = "_".join(model_names)
    output_dir = os.path.join(outdir, samplename, isotype)
    os.makedirs(output_dir, exist_ok=True)

    for state, y, hard_pred, soft_pred, soft_prob in (
        ('test', ytest, voting_hard_test, voting_soft_test, pro_voting_soft_test),
        ('train', ytrain, voting_hard_train, voting_soft_train, pro_voting_soft_train),
    ):
        with open(os.path.join(output_dir, f"{model_name_all}_{features_num}_{state}_hard_fusion.csv"),
                  'w', newline='') as f:
            csv.writer(f, delimiter='\t').writerow(
                [model_name_all] + calculate_metrics_no_auc(samplename, isotype, state, y, hard_pred))

        with open(os.path.join(output_dir, f"{model_name_all}_{features_num}_{state}_soft_fusion.csv"),
                  'w', newline='') as f:
            csv.writer(f, delimiter='\t').writerow(
                [model_name_all] + calculate_metrics(samplename, isotype, state, y, soft_pred, soft_prob))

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

def main(samplename: str, outdir: str, isotype: str,
         feature_dir: str = DEFAULT_FEATURE_DIR) -> None:
    if isotype not in ISOTYPE_PARAMS:
        raise ValueError(f"Unsupported isotype: {isotype}")

    params = ISOTYPE_PARAMS[isotype]
    features_num = params['features_num']
    retained_columns = params['retained_columns']

    xtrain, xtest = load_inputs(outdir, samplename, isotype, retained_columns, feature_dir)

    ytrain = xtrain[['Flag']]
    xtrain = xtrain.drop(['Flag'], axis=1)
    ytest = xtest[['Flag']]
    xtest = xtest.drop(['Flag'], axis=1)

    models = [load_model(outdir, samplename, isotype, name, features_num)
              for name in BASE_MODELS]

    for combo in MODEL_COMBINATIONS:
        combo_models = [models[BASE_MODELS.index(name)] for name in combo]
        voting_soft_hard(combo_models, list(combo), xtrain, xtest,
                         ytrain, ytest, outdir, samplename, isotype, features_num)

ISOTYPE_PARAMS: Dict[str, Dict[str, Any]] = {
    'IgM': {
        'features_num': 86,
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'tilt_loc_23', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'T>C', 'Region', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'tilt_loc_-3-2', 'G>C', 'A>G', 'C>G', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'MutType', 'rise_loc_-10', 'A>C', 'mut_base', 'T>A', 'base_loc_1', 'C>A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_34', 'tilt_loc_01', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'twist_loc_12', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'Flag']
    },
    'IgD': {
        'features_num': 84,
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'Region', 'T>C', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'ref_GG', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'G>C', 'A>G', 'C>G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 'mut_base', 'T>A', 'A>C', 'base_loc_1', 'C>A', 'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'mut_TT', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'Flag']
    },
    'IgE': {
        'features_num': 62,
        'retained_columns': ['num_baseG_loc_-2to2', 'C>G', 'mut_GG', 'base_loc_-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'ref_GG', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'FR1-FR3_SHM', 'mut_base', 'ref_TT', 'query_pos_r', 'base_loc_2', 'MutType', 'rise_loc_-10', 'ref_pos', 'num_baseCG_loc_-4to4', 'T>A', 'A>C', 'num_baseT_loc_-2to2', 'ref_base_f1', 'segment_SHM', 'num_baseG_loc_-4to4', 'FR1-FR3_SHM_rate', 'ref_CC', 'base_loc_1', 'C>A', 'num_baseA_loc_-4to4', 'slide_loc_23', 'base_loc_-4', 'num_baseCG_loc_-1to1', 'ref_base', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'ref_AA', 'G>T', 'C>T', 'FR1-FR3_len', 'ref_base_r1', 'Region', 'T>C', 'num_baseT_loc_-4to4', 'mut_CC', 'A>G', 'G>C', 'mut_TT', 'shift_loc_01', 'base_loc_3', 'rise_loc_12', 'num_baseT_loc_-1to1', 'A>T', 'num_baseC_loc_-2to2', 'G>A', 'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f', 'Flag']
    },
    'IgG': {
        'features_num': 86,
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'Region', 'T>C', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'query_pos_r', 'slide_loc_-4-3', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-1to1', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'G>C', 'A>G', 'C>G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 'mut_base', 'T>A', 'A>C', 'base_loc_1', 'C>A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'ref_TT', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'num_baseT_loc_-1to1', 'shift_loc_-4-3', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'roll_loc_01', 'Flag']
    },
    'IgA': {
        'features_num': 76,
        'retained_columns': ['num_baseG_loc_-2to2', 'C>G', 'base_loc_-2', 'G>A', 'slide_loc_34', 'rise_loc_-2-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'base_loc_-1', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'slide_loc_12', 'FR1-FR3_SHM', 'shift_loc_12', 'query_pos_r', 'slide_loc_01', 'base_loc_2', 'slide_loc_-4-3', 'rise_loc_-10', 'MutType', 'ref_pos', 'num_baseCG_loc_-4to4', 'mut_base', 'base_loc_4', 'num_baseT_loc_-2to2', 'A>C', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'T>A', 'rise_loc_34', 'C>A', 'slide_loc_23', 'ref_base_f1', 'base_loc_1', 'num_baseCG_loc_-1to1', 'FR1-FR3_SHM_rate', 'ref_base', 'num_baseA_loc_-1to1', 'base_loc_-4', 'shift_loc_-2-1', 'shift_loc_-3-2', 'query_pos_rate', 'T>G', 'num_baseA_loc_-4to4', 'G>T', 'shift_loc_-10', 'C>T', 'FR1-FR3_len', 'ref_base_r1', 'rise_loc_23', 'tilt_loc_12', 'T>C', 'Region', 'num_baseT_loc_-4to4', 'mut_CC', 'rise_loc_-4-3', 'G>C', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_01', 'num_baseT_loc_-1to1', 'A>T', 'shift_loc_23', 'num_baseC_loc_-2to2', 'rise_loc_-3-2', 'A>G', 'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f', 'Flag']
    },
}

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        

        main(samplename, outdir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype")
