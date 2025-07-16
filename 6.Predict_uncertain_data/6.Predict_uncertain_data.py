import sys
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from joblib import load
from typing import Dict, List, Tuple, Union, Any

def get_model(model_dir: str, samplename: str, isotype: str, model_name: str, features_num: int) -> Any:
    """Load a pre-trained model from a joblib file."""
    try:
        model_path = f"{model_dir}/{samplename}_{isotype}_{model_name}_{features_num}.joblib"
        return load(model_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file not found: {model_path}")
    except Exception as e:
        raise RuntimeError(f"Error loading model {model_name}: {str(e)}")

def save_predict_result(model: Any, model_name: str, xtest: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Generate predictions and probabilities for a given model."""
    try:
        if model_name in ['CAB', 'RF']:
            ypred_test = model.predict(xtest)
            predictions_test = model.predict_proba(xtest)[:, 1]
        elif model_name == 'XGB':
            dtest = xgb.DMatrix(xtest)
            predictions_test = model.predict(dtest)
            ypred_test = (predictions_test > 0.5).astype(int)
        elif model_name == 'LGB':
            predictions_test = model.predict(xtest)
            ypred_test = (predictions_test > 0.5).astype(int)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        return predictions_test, ypred_test
    except Exception as e:
        raise RuntimeError(f"Error generating predictions for {model_name}: {str(e)}")

def voting_soft_hard(model_list: List[Any], model_name_list: List[str], xtest: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Perform soft voting ensemble and return probabilities and predictions."""
    try:
        pro_test_all = np.zeros(xtest.shape[0])
        pred_test_all = np.zeros(xtest.shape[0])
        
        for model, model_name in zip(model_list, model_name_list):
            pro_test, pred_test = save_predict_result(model, model_name, xtest)
            pro_test_all += pro_test
            pred_test_all += pred_test
        
        n_models = len(model_name_list)
        voting_soft_test = (pro_test_all / n_models > 0.5).astype(int)
        pro_voting_soft_test = pro_test_all / n_models
        return pro_voting_soft_test, voting_soft_test
    except Exception as e:
        raise RuntimeError(f"Error in voting ensemble: {str(e)}")

def main(model_dir: str, samplename: str, outdir: str, isotype: str, new_features: str, 
         features_num: int, retained_columns: List[str]) -> None:
    """Load models, perform predictions, and save results."""
    try:
        # Verify that MutType is in retained_columns for IgM, IgD, IgA
        if isotype in ['IgM', 'IgD', 'IgA'] and 'MutType' not in retained_columns:
            raise ValueError(f"MutType is required in retained_columns for isotype {isotype}")
        
        xtest = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/total_discarded_CreateFeatures_OE.csv", 
                           sep='\t', usecols=retained_columns)
        xtest_ori_data = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/total_discarded_CreateFeatures.csv", 
                                    sep='\t', usecols=['Sequence_flag', 'clone_id', 'read_id'])
        
        # Verify feature order
        if xtest.columns[3] != 'MutType' and isotype in ['IgM', 'IgD', 'IgA']:
            raise ValueError(f"Expected 'MutType' at position 3, found '{xtest.columns[3]}' in input data")
        
        os.makedirs(f"{outdir}/{samplename}/{isotype}", exist_ok=True)
        
        model_cab = get_model(model_dir, samplename, isotype, 'CAB', features_num)
        
        if isotype == 'IgE':
            model_lgb = get_model(model_dir, samplename, isotype, 'LGB', features_num)
            model_list = [[model_lgb, model_cab]]
            model_name_list = [['LGB', 'CAB']]
        elif isotype == 'IgG':
            model_rf = get_model(model_dir, samplename, isotype, 'RF', features_num)
            model_list = [[model_cab, model_rf]]
            model_name_list = [['CAB', 'RF']]
        else:
            model_list = [[model_cab]]
            model_name_list = [['CAB']]
        
        for models, names in zip(model_list, model_name_list):
            if len(names) > 1:
                test_prediction_probe, test_prediction = voting_soft_hard(models, names, xtest)
                output_file = f"{outdir}/{samplename}/{isotype}/{samplename}_discarded_predict.csv"
            else:
                test_prediction_probe, test_prediction = save_predict_result(models[0], names[0], xtest)
                output_file = f"{outdir}/{samplename}/{isotype}/{samplename}_discarded_predict.csv"
            
            xtest_ori_data['predict'] = pd.DataFrame(test_prediction)
            xtest_ori_data['predict_probe'] = pd.DataFrame(test_prediction_probe)
            xtest_ori_data.to_csv(output_file, sep="\t", index=False)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Input file not found: {str(e)}")
    except Exception as e:
        # Print input columns for debugging if feature mismatch occurs
        if "MutType" in str(e):
            try:
                df = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{new_features}/total_discarded_CreateFeatures_OE.csv", 
                                sep='\t', nrows=1)
                print(f"Input columns: {list(df.columns)}")
            except:
                pass
        raise RuntimeError(f"Error in main function: {str(e)}")

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        model_dir = sys.argv[4]

        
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
                    'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2'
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
                    'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2'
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
                    'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f'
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
                    'slide_loc_-3-2', 'roll_loc_01'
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
                    'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f'
                ]
            }
        }

        if isotype not in isotype_params:
            raise ValueError(f"Unsupported isotype: {isotype}")

        params = isotype_params[isotype]
        main(model_dir, samplename, outdir, isotype, new_features, params['features_num'], params['retained_columns'])
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype, model_dir")
