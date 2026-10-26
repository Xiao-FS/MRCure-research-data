import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import load
import xgboost as xgb

DISCARDED_FEATURE_FILE = 'total_discarded_CreateFeatures_OE.csv'
DISCARDED_META_FILE = 'total_discarded_CreateFeatures.csv'

META_COLUMNS: List[str] = ['Sequence_flag', 'clone_id', 'read_id']

def load_model(model_dir: str, samplename: str, isotype: str,
               model_name: str, features_num: int) -> Any:
    path = os.path.join(model_dir, f"{samplename}_{isotype}_{model_name}_{features_num}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return load(path)

def predict_test(model_name: str, model: Any, xtest: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if model_name in ('CAB', 'RF'):
        pred = model.predict(xtest)
        prob = model.predict_proba(xtest)[:, 1]
    elif model_name == 'XGB':
        prob = model.predict(xgb.DMatrix(xtest))
        pred = prob.copy()
        pred[prob > 0.5] = 1
        pred[pred != 1] = 0
    elif model_name == 'LGB':
        prob = model.predict(xtest)
        pred = prob.copy()
        pred[prob > 0.5] = 1
        pred[pred != 1] = 0
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return pd.DataFrame(prob), pd.DataFrame(pred)

def soft_vote(models: Sequence[Any], model_names: Sequence[str],
              xtest: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n_models = len(models)

    prob_sum = pd.DataFrame(np.zeros(xtest.shape[0]))
    pred_sum = pd.DataFrame(np.zeros(xtest.shape[0]))
    for model, name in zip(models, model_names):
        prob, pred = predict_test(name, model, xtest)
        prob_sum = prob_sum + prob
        pred_sum = pred_sum + pred

    mean_prob = prob_sum / n_models
    soft_pred = (mean_prob > 0.5) * 1
    return mean_prob, soft_pred

def load_feature_file(feature_path: str, retained_columns: List[str]) -> pd.DataFrame:
    header = pd.read_csv(feature_path, sep='\t', nrows=0).columns.tolist()
    rename_map = {c: c.replace('ref_mut__', '').replace('*', '>')
                  for c in header if c.startswith('ref_mut__')}
    if rename_map:
        old_to_new = {new: old for old, new in rename_map.items()}
        usecols = [old_to_new.get(c, c) for c in retained_columns]
        return pd.read_csv(feature_path, sep='\t', usecols=usecols).rename(columns=rename_map)
    return pd.read_csv(feature_path, sep='\t', usecols=retained_columns)

def load_inputs(outdir: str, samplename: str, isotype: str,
                retained_columns: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_path = os.path.join(outdir, samplename, isotype,
                                'featuresCreation', DISCARDED_FEATURE_FILE)
    meta_path = os.path.join(outdir, samplename, isotype,
                             'featuresCreation', DISCARDED_META_FILE)
    for path in (feature_path, meta_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")

    xtest = load_feature_file(feature_path, retained_columns)
    meta = pd.read_csv(meta_path, sep='\t', usecols=META_COLUMNS)
    return xtest, meta

def main(samplename: str, outdir: str, isotype: str, model_dir: str) -> None:
    if isotype not in ISOTYPE_PARAMS:
        raise ValueError(f"Unsupported isotype: {isotype}")

    params = ISOTYPE_PARAMS[isotype]
    features_num = params['features_num']
    retained_columns = params['retained_columns']
    model_names = params['model_names']

    xtest, meta = load_inputs(outdir, samplename, isotype, retained_columns)

    models = [load_model(model_dir, samplename, isotype, name, features_num)
              for name in model_names]
    if len(models) == 1:
        prob, pred = predict_test(model_names[0], models[0], xtest)
    else:
        prob, pred = soft_vote(models, model_names, xtest)

    meta['predict'] = pd.DataFrame(pred)
    meta['predict_probe'] = pd.DataFrame(prob)
    print(meta.shape)

    output_dir = os.path.join(outdir, samplename, isotype)
    os.makedirs(output_dir, exist_ok=True)
    meta.to_csv(os.path.join(output_dir, f'{samplename}_discarded_predict.csv'),
                sep='\t', index=False)

ISOTYPE_PARAMS: Dict[str, Dict[str, Any]] = {
    'IgM': {
        'features_num': 86,
        'model_names': ('CAB',),
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'tilt_loc_23', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'T>C', 'Region', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'tilt_loc_-3-2', 'G>C', 'A>G', 'C>G', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'MutType', 'rise_loc_-10', 'A>C', 'mut_base', 'T>A', 'base_loc_1', 'C>A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_34', 'tilt_loc_01', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'twist_loc_12', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2']
    },
    'IgD': {
        'features_num': 84,
        'model_names': ('CAB',),
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'Region', 'T>C', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'ref_GG', 'query_pos_r', 'twist_loc_-10', 'slide_loc_-4-3', 'num_baseG_loc_-4to4', 'segment_SHM', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'G>C', 'A>G', 'C>G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 'mut_base', 'T>A', 'A>C', 'base_loc_1', 'C>A', 'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'mut_TT', 'shift_loc_34', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'tilt_loc_-2-1', 'num_baseT_loc_-1to1', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2']
    },
    'IgE': {
        'features_num': 62,
        'model_names': ('LGB', 'CAB'),
        'retained_columns': ['num_baseG_loc_-2to2', 'C>G', 'mut_GG', 'base_loc_-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'ref_GG', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'FR1-FR3_SHM', 'mut_base', 'ref_TT', 'query_pos_r', 'base_loc_2', 'MutType', 'rise_loc_-10', 'ref_pos', 'num_baseCG_loc_-4to4', 'T>A', 'A>C', 'num_baseT_loc_-2to2', 'ref_base_f1', 'segment_SHM', 'num_baseG_loc_-4to4', 'FR1-FR3_SHM_rate', 'ref_CC', 'base_loc_1', 'C>A', 'num_baseA_loc_-4to4', 'slide_loc_23', 'base_loc_-4', 'num_baseCG_loc_-1to1', 'ref_base', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'ref_AA', 'G>T', 'C>T', 'FR1-FR3_len', 'ref_base_r1', 'Region', 'T>C', 'num_baseT_loc_-4to4', 'mut_CC', 'A>G', 'G>C', 'mut_TT', 'shift_loc_01', 'base_loc_3', 'rise_loc_12', 'num_baseT_loc_-1to1', 'A>T', 'num_baseC_loc_-2to2', 'G>A', 'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f']
    },
    'IgG': {
        'features_num': 86,
        'model_names': ('CAB', 'RF'),
        'retained_columns': ['slide_loc_34', 'twist_loc_01', 'num_baseCG_loc_-2to2', 'shift_loc_12', 'slide_loc_01', 'rise_loc_34', 'num_baseT_loc_-2to2', 'FR1-FR3_SHM_rate', 'num_baseCG_loc_-1to1', 'ref_base', 'shift_loc_-3-2', 'C>T', 'FR1-FR3_len', 'Region', 'T>C', 'rise_loc_-4-3', 'G>A', 'rise_loc_01', 'num_baseC_loc_-4to4', 'num_baseG_loc_-2to2', 'base_loc_-3', 'query_pos_r', 'slide_loc_-4-3', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'slide_loc_23', 'base_loc_-4', 'num_baseA_loc_-1to1', 'num_baseA_loc_-2to2', 'query_pos_rate', 'T>G', 'rise_loc_23', 'shift_loc_01', 'A>T', 'rise_loc_-3-2', 'num_baseC_loc_-2to2', 'G>C', 'A>G', 'C>G', 'mut_GG', 'rise_loc_-2-1', 'slide_loc_-10', 'mut_base_quality', 'mut_AA', 'slide_loc_12', 'FR1-FR3_SHM', 'rise_loc_-10', 'MutType', 'mut_base', 'T>A', 'A>C', 'base_loc_1', 'C>A', 'slide_loc_-2-1', 'ref_AA', 'shift_loc_-10', 'tilt_loc_01', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_23', 'query_pos_f', 'base_loc_-2', 'base_loc_-1', 'PosType', 'num_baseC_loc_-1to1', 'ref_TT', 'base_loc_2', 'ref_pos', 'num_baseCG_loc_-4to4', 'base_loc_4', 'ref_base_f1', 'num_baseA_loc_-4to4', 'G>T', 'ref_base_r1', 'tilt_loc_12', 'num_baseT_loc_-4to4', 'mut_CC', 'num_baseT_loc_-1to1', 'shift_loc_-4-3', 'shift_loc_-2-1', 'num_baseG_loc_-1to1', 'slide_loc_-3-2', 'roll_loc_01']
    },
    'IgA': {
        'features_num': 76,
        'model_names': ('CAB',),
        'retained_columns': ['num_baseG_loc_-2to2', 'C>G', 'base_loc_-2', 'G>A', 'slide_loc_34', 'rise_loc_-2-1', 'base_loc_-3', 'slide_loc_-10', 'PosType', 'base_loc_-1', 'mut_base_quality', 'mut_AA', 'num_baseC_loc_-1to1', 'num_baseCG_loc_-2to2', 'slide_loc_12', 'FR1-FR3_SHM', 'shift_loc_12', 'query_pos_r', 'slide_loc_01', 'base_loc_2', 'slide_loc_-4-3', 'rise_loc_-10', 'MutType', 'ref_pos', 'num_baseCG_loc_-4to4', 'mut_base', 'base_loc_4', 'num_baseT_loc_-2to2', 'A>C', 'segment_SHM', 'num_baseG_loc_-4to4', 'ref_CC', 'T>A', 'rise_loc_34', 'C>A', 'slide_loc_23', 'ref_base_f1', 'base_loc_1', 'num_baseCG_loc_-1to1', 'FR1-FR3_SHM_rate', 'ref_base', 'num_baseA_loc_-1to1', 'base_loc_-4', 'shift_loc_-2-1', 'shift_loc_-3-2', 'query_pos_rate', 'T>G', 'num_baseA_loc_-4to4', 'G>T', 'shift_loc_-10', 'C>T', 'FR1-FR3_len', 'ref_base_r1', 'rise_loc_23', 'tilt_loc_12', 'T>C', 'Region', 'num_baseT_loc_-4to4', 'mut_CC', 'rise_loc_-4-3', 'G>C', 'shift_loc_34', 'mut_TT', 'rise_loc_12', 'base_loc_3', 'shift_loc_01', 'num_baseT_loc_-1to1', 'A>T', 'shift_loc_23', 'num_baseC_loc_-2to2', 'rise_loc_-3-2', 'A>G', 'rise_loc_01', 'num_baseG_loc_-1to1', 'num_baseC_loc_-4to4', 'query_pos_f']
    },
}

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        isotype = sys.argv[3]
        model_dir = sys.argv[4]

        main(samplename, outdir, isotype, model_dir)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, isotype, model_dir")
