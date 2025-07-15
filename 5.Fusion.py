import sys
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, matthews_corrcoef
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from joblib import load
from typing import Dict, List, Tuple, Union, Any

def get_model(outdir: str, samplename: str, isotype: str, model_name: str, features_num: int) -> Any:
    """Load a pre-trained model from a joblib file."""
    try:
        model_path = f"{outdir}/{samplename}_{isotype}_{model_name}_{features_num}.joblib"
        return load(model_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file not found: {model_path}")
    except Exception as e:
        raise RuntimeError(f"Error loading model {model_name}: {str(e)}")

def calculate_metrics(samplename: str, isotype: str, state: str, gt: np.ndarray, pred: np.ndarray, 
                     prob: np.ndarray = None) -> List[Union[str, int, float]]:
    """Calculate classification metrics and return them as a list."""
    try:
        confusion = confusion_matrix(gt, pred)
        tn, fp, fn, tp = confusion.ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0
        mcc = matthews_corrcoef(gt, pred)
        
        result = [samplename, isotype, state, tn, fp, fn, tp, 
                  f"{accuracy:.4f}", f"{recall:.4f}", f"{specificity:.4f}", f"{f1:.4f}", f"{mcc:.4f}"]
        if prob is not None:
            auc = roc_auc_score(gt, prob)
            result.append(f"{auc:.4f}")
        return result
    except Exception as e:
        raise RuntimeError(f"Error calculating metrics: {str(e)}")

def save_predict_result(model: Any, model_name: str, xtrain: pd.DataFrame, ytrain: pd.DataFrame, 
                       xtest: pd.DataFrame, ytest: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate predictions for a given model."""
    try:
        if model_name == 'XGB':
            train_data = xgb.DMatrix(xtrain)
            test_data = xgb.DMatrix(xtest)
            predictions_test = model.predict(test_data)
            ypred_test = (predictions_test > 0.5).astype(int)
            predictions_train = model.predict(train_data)
            ypred_train = (predictions_train > 0.5).astype(int)
        elif model_name in ['CAB', 'RF']:
            ypred_test = model.predict(xtest)
            predictions_test = model.predict_proba(xtest)[:, 1]
            ypred_train = model.predict(xtrain)
            predictions_train = model.predict_proba(xtrain)[:, 1]
        elif model_name == 'LGB':
            predictions_test = model.predict(xtest)
            ypred_test = (predictions_test > 0.5).astype(int)
            predictions_train = model.predict(xtrain)
            ypred_train = (predictions_train > 0.5).astype(int)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        return predictions_test, ypred_test, predictions_train, ypred_train
    except Exception as e:
        raise RuntimeError(f"Error generating predictions for {model_name}: {str(e)}")

def voting_soft_hard(model_list: List[Any], model_name_list: List[str], xtrain: pd.DataFrame, xtest: pd.DataFrame, 
                     ytrain: pd.DataFrame, ytest: pd.DataFrame, samplename: str, isotype: str, features_num: int, 
                     outdir: str) -> None:
    """Perform soft and hard voting ensemble and save metrics."""
    try:
        pro_test_all = np.zeros(xtest.shape[0])
        pred_test_all = np.zeros(xtest.shape[0])
        pro_train_all = np.zeros(xtrain.shape[0])
        pred_train_all = np.zeros(xtrain.shape[0])
        
        for model, model_name in zip(model_list, model_name_list):
            pro_test, pred_test, pro_train, pred_train = save_predict_result(
                model, model_name, xtrain, ytrain, xtest, ytest)
            pro_test_all += pro_test
            pred_test_all += pred_test
            pro_train_all += pro_train
            pred_train_all += pred_train
        
        n_models = len(model_name_list)
        voting_soft_test = (pro_test_all / n_models > 0.5).astype(int)
        voting_soft_train = (pro_train_all / n_models > 0.5).astype(int)
        pro_voting_soft_test = pro_test_all / n_models
        pro_voting_soft_train = pro_train_all / n_models
        voting_hard_test = (pred_test_all / n_models > 0.5).astype(int)
        voting_hard_train = (pred_train_all / n_models > 0.5).astype(int)
        
        model_name_all = "_".join(model_name_list)
        os.makedirs(f"{outdir}/{samplename}/{isotype}", exist_ok=True)
        
        title = ["model", "samplename", "isotype", "state", "TN", "FP", "FN", "TP", 
                 "ACC", "SN", "SP", "F1", "S_MCC", "AUC"]
        
        with open(f"{outdir}/{samplename}/{isotype}/{model_name_all}_{features_num}_test_hard_fusion.csv", 'w') as f:
            f.write('\t'.join(map(str, [model_name_all] + calculate_metrics(samplename, isotype, 'test', 
                                                                           ytest.values.ravel(), voting_hard_test))) + '\n')
        
        with open(f"{outdir}/{samplename}/{isotype}/{model_name_all}_{features_num}_test_soft_fusion.csv", 'w') as f:
            f.write('\t'.join(map(str, title)) + '\n')
            f.write('\t'.join(map(str, [model_name_all] + calculate_metrics(samplename, isotype, 'test', 
                                                                           ytest.values.ravel(), voting_soft_test, 
                                                                           pro_voting_soft_test))) + '\n')
        
        with open(f"{outdir}/{samplename}/{isotype}/{model_name_all}_{features_num}_train_hard_fusion.csv", 'w') as f:
            f.write('\t'.join(map(str, [model_name_all] + calculate_metrics(samplename, isotype, 'train', 
                                                                           ytrain.values.ravel(), voting_hard_train))) + '\n')
        
        with open(f"{outdir}/{samplename}/{isotype}/{model_name_all}_{features_num}_train_soft_fusion.csv", 'w') as f:
            f.write('\t'.join(map(str, title)) + '\n')
            f.write('\t'.join(map(str, [model_name_all] + calculate_metrics(samplename, isotype, 'train', 
                                                                           ytrain.values.ravel(), voting_soft_train, 
                                                                           pro_voting_soft_train))) + '\n')
    except Exception as e:
        raise RuntimeError(f"Error in voting ensemble: {str(e)}")

def main(outdir: str, samplename: str, isotype: str, new_features: str, 
         features_num: int, retained_columns: List[str]) -> None:
    """Load models, perform ensemble voting, and save results."""
    try:
        xtrain = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/train_CreateFeatures_OE.csv", 
                            sep='\t', usecols=retained_columns)
        xtest = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/test_CreateFeatures_OE.csv", 
                           sep='\t', usecols=retained_columns)
        
        ytrain = xtrain[['Flag']]
        xtrain = xtrain.drop(['Flag'], axis=1)
        ytest = xtest[['Flag']]
        xtest = xtest.drop(['Flag'], axis=1)
        
        model_names = ['LGB', 'CAB', 'RF']
        models = [get_model(outdir, samplename, isotype, name, features_num) for name in model_names]
        
        model_combinations = [
            (['LGB', 'CAB'], [models[0], models[1]]),
            (['LGB', 'RF'], [models[0], models[2]]),
            (['CAB', 'RF'], [models[1], models[2]]),
            (['LGB', 'CAB', 'RF'], models)
        ]
        
        for model_name_list, model_list in model_combinations:
            voting_soft_hard(model_list, model_name_list, xtrain, xtest, ytrain, ytest, 
                            samplename, isotype, features_num, outdir)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Input file not found: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error in main function: {str(e)}")

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
      
        new_features = 'featuresCreation'
        
        isotype_params = {
            'IgM': {
                'features_num': 86,
                'retained_columns': [
                    'slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 
                    'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'tilt_loc_23', 'num_baseCG_loc_-1to1', 
                    'ref_base', 'shift_loc_-3-2', 'ref_mut__C*T', 'FR1-FR3_len', 'ref_mut__T*C', 'Region', 
                    'rise_loc_-4-3', 'ref_mut__G*A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 
                    'base_loc_-3', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 
                    'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 
                    'ref_mut__T*G', 'rise_loc_23', 'shift_loc_01', 'ref_mut__A*T', 'rise_loc_-3-2', 
                    'num_baseC_loc_-2to2', 'tilt_loc_-3-2', 'ref_mut__G*C', 'ref_mut__A*G', 'ref_mut__C*G', 
                    'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 
                    'MutType', 'rise_loc_-10', 'ref_mut__A*C', 'mut_base', 'ref_mut__T*A', 'base_loc_1', 
                    'ref_mut__C*A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_34', 'tilt_loc_01', 
                    'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 
                    'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 
                    'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'ref_mut__G*T', 'ref_base_r1', 'tilt_loc_12', 
                    'num_baseT_loc_-4to4', 'mut_CC', 'twist_loc_12', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 
                    'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'Flag'
                ]
            },
            'IgD': {
                'features_num': 84,
                'retained_columns': [
                    'slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 
                    'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 
                    'shift_loc_-3-2', 'ref_mut__C*T', 'FR1-FR3_len', 'Region', 'ref_mut__T*C', 'rise_loc_-4-3', 
                    'ref_mut__G*A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 
                    'ref_GG', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 
                    'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'ref_mut__T*G', 
                    'rise_loc_23', 'shift_loc_01', 'ref_mut__A*T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 
                    'ref_mut__G*C', 'ref_mut__A*G', 'ref_mut__C*G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 
                    'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 
                    'mut_base', 'ref_mut__T*A', 'ref_mut__A*C', 'base_loc_1', 'ref_mut__C*A', 'ref_AA', 
                    'shift_loc_-10', 'tilt_loc_01', 'mut_TT', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 
                    'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 
                    'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 
                    'ref_mut__G*T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'tilt_loc_-2-1', 
                    'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'Flag'
                ]
            },
            'IgE': {
                'features_num': 62,
                'retained_columns': [
                    'num_baseG_loc_-2to2', 'ref_mut__C*G', 'mut_GG', 'base_loc_-1', 'base_loc_-3', 'slide_loc_-10', 
                    'PosType', 'ref_GG', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 
                    'FR1-FR3_SHM', 'mut_base', 'ref_TT', 'query_pos_r', 'base_loc_2', 'MutType', 'rise_loc_-10', 
                    'ref_pos', 'num_baseCG_loc_-4to4', 'ref_mut__T*A', 'ref_mut__A*C', 'num_baseT_loc_-2to2', 
                    'ref_base_f1', 'segment_SHM', 'num_baseG_loc_-4to4', 'FR1-FR3_SHM_rate', 'ref_CC', 'base_loc_1', 
                    'ref_mut__C*A', 'num_baseA_loc_-4to4', 'slide_loc_23', 'base_loc_-4', 'num_baseCG_loc_-1to1', 
                    'ref_base', 'num_baseA_loc_-2to2', 'query_pos_rate', 'ref_mut__T*G', 'ref_AA', 'ref_mut__G*T', 
                    'ref_mut__C*T', 'FR1-FR3_len', 'ref_base_r1', 'Region', 'ref_mut__T*C', 'num_baseT_loc_-4to4', 
                    'mut_CC', 'ref_mut__A*G', 'ref_mut__G*C', 'mut_TT', 'shift_loc_01', 'base_loc_3', 'rise_loc_12', 
                    'num_baseT_loc_-1to1', 'ref_mut__A*T', 'num_baseC_loc_-2to2', 'ref_mut__G*A', 'rise_loc_01', 
                    'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f', 'Flag'
                ]
            },
            'IgG': {
                'features_num': 86,
                'retained_columns': [
                    'slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 
                    'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 
                    'shift_loc_-3-2', 'ref_mut__C*T', 'FR1-FR3_len', 'Region', 'ref_mut__T*C', 'rise_loc_-4-3', 
                    'ref_mut__G*A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 
                    'query_pos_r', 'slide_loc_-4-3', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'slide_loc_23', 
                    'base_loc_-4', 'num_baseA_loc_-1to1', 'num_baseA_loc_-2to2', 'query_pos_rate', 'ref_mut__T*G', 
                    'rise_loc_23', 'shift_loc_01', 'ref_mut__A*T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 
                    'ref_mut__G*C', 'ref_mut__A*G', 'ref_mut__C*G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 
                    'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 
                    'mut_base', 'ref_mut__T*A', 'ref_mut__A*C', 'base_loc_1', 'ref_mut__C*A', 'slide_loc_-2-1', 
                    'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 
                    'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 
                    'ref_TT', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 
                    'num_baseA_loc_-4to4', 'ref_mut__G*T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 
                    'mut_CC', 'num_baseT_loc_-1to1', 'shift_loc_-4-3', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 
                    'slide_loc_-3-2', 'roll_loc_01', 'Flag'
                ]
            },
            'IgA': {
                'features_num': 76,
                'retained_columns': [
                    'num_baseG_loc_-2to2', 'ref_mut__C*G', 'base_loc_-2', 'ref_mut__G*A', 'slide_loc_34', 
                    'rise_loc_-2-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'base_loc_-1', 'mut_base_quality', 
                    'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'slide_loc_12', 'FR1-FR3_SHM', 
                    'shift_loc_12', 'query_pos_r', 'slide_loc_01', 'base_loc_2', 'slide_loc_-4-3', 'rise_loc_-10', 
                    'MutType', 'ref_pos', 'num_baseCG_loc_-4to4', 'mut_base', 'base_loc_4', 'num_baseT_loc_-2to2', 
                    'ref_mut__A*C', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'ref_mut__T*A', 'rise_loc_34', 
                    'ref_mut__C*A', 'slide_loc_23', 'ref_base_f1', 'base_loc_1', 'num_baseCG_loc_-1to1', 
                    'FR1-FR3_SHM_rate', 'ref_base', 'num_baseA_loc_-1to1', 'base_loc_-4', 'shift_loc_-2-1', 
                    'shift_loc_-3-2', 'query_pos_rate', 'ref_mut__T*G', 'num_baseA_loc_-4to4', 'ref_mut__G*T', 
                    'shift_loc_-10', 'ref_mut__C*T', 'FR1-FR3_len', 'ref_base_r1', 'rise_loc_23', 'tilt_loc_12', 
                    'ref_mut__T*C', 'Region', 'num_baseT_loc_-4to4', 'mut_CC', 'rise_loc_-4-3', 'ref_mut__G*C', 
                    'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_01', 'num_baseT_loc_-1to1', 
                    'ref_mut__A*T', 'shift_loc_23', 'num_baseC_loc_-2to2', 'rise_loc_-3-2', 'ref_mut__A*G', 
                    'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f', 'Flag'
                ]
            }
        }

        if isotype not in isotype_params:
            raise ValueError(f"Unsupported isotype: {isotype}")

        params = isotype_params[isotype]
        main(outdir, samplename, isotype, new_features, params['features_num'], params['retained_columns'])
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype")
