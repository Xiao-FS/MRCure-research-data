#numpy==1.21.0 pandas==1.3.0#
import csv
import os
import math
import pandas as pd
import numpy as np
import random
from collections import Counter
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Union

nt = ['A', 'C', 'G', 'T']

DD = {
    'AA': [0.026, 0.038, 0.020, 1.69, 2.26, 7.65], 'AT': [0.033, 0.036, 0.022, 1.03, 3.83, 9.07],
    'AC': [0.036, 0.038, 0.023, 1.32, 3.03, 8.93], 'AG': [0.031, 0.037, 0.019, 1.46, 2.03, 7.08],
    'TT': [0.026, 0.038, 0.020, 1.69, 2.26, 7.65], 'TA': [0.017, 0.018, 0.016, 0.72, 1.20, 6.23],
    'TC': [0.025, 0.038, 0.020, 1.32, 1.93, 8.56], 'TG': [0.016, 0.025, 0.017, 1.07, 1.78, 6.38],
    'CC': [0.026, 0.042, 0.019, 1.43, 1.65, 8.04], 'CA': [0.016, 0.025, 0.017, 1.07, 1.78, 6.38],
    'CG': [0.014, 0.026, 0.016, 1.08, 2.00, 6.23], 'CT': [0.031, 0.037, 0.019, 1.46, 2.03, 7.08],
    'GG': [0.026, 0.042, 0.019, 1.43, 1.65, 8.04], 'GA': [0.025, 0.038, 0.020, 1.32, 1.93, 8.56],
    'GC': [0.025, 0.036, 0.026, 1.20, 2.61, 9.53], 'GT': [0.036, 0.038, 0.023, 1.32, 3.03, 8.93]
}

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

def get_string(seq: str, index: int) -> List[str]:
    """Extract dinucleotides from a sequence starting at the given index."""
    return [seq[i:i+2] for i in range(index, len(seq)-1)]

def map_value(LL: List[str], DD: Dict[str, List[float]]) -> List[List[float]]:
    """Map dinucleotides to their feature values from the DD dictionary."""
    return [DD[rec] for rec in LL]

def posi_base(input_data: pd.DataFrame) -> pd.DataFrame:
    """Extract 8 bases (excluding position 0) from a 9-base segment."""
    data_base = pd.DataFrame(input_data['segment'].str.split("", 9, expand=True)).iloc[:, 1:10]
    list_name = [f'base_loc_{i}' for i in range(-4, 5)]
    data_base.columns = list_name
    data_base.drop(columns=["base_loc_0"], inplace=True)
    return data_base

def get_3d_data(input_data: pd.DataFrame) -> pd.DataFrame:
    """Generate 3D structural features for dinucleotides in the segment."""
    column_names_3D = []
    for i in range(-5, 3):
        temp = [str(i+1), str(i+2)]
        temp_name = "".join(temp)
        for feat in ["twist", "tilt", "roll", "shift", "slide", "rise"]:
            column_names_3D.append(f"{feat}_loc_{temp_name}")

    input_data['0_start'] = input_data['segment'].apply(lambda x: get_string(x, 0))
    input_data['value'] = input_data['0_start'].apply(lambda x: map_value(x, DD))
    input_data['feat'] = input_data['value'].apply(lambda x: np.array(x).reshape(1, -1))
    mytest = np.array(list(input_data['feat'])).flatten().reshape([-1, 48])
    data_3d_c = pd.DataFrame(mytest, columns=column_names_3D)
    return data_3d_c

def get_9bases_content(tempdata: pd.DataFrame) -> pd.DataFrame:
    """Count A, C, G, T, and CG in 9-base segments."""
    mytrain = np.zeros([len(tempdata), 4])
    for ind_, row in tempdata.iterrows():
        cont = Counter('ACGT' + row['segment'])
        mytrain[ind_, :] = np.array(list(cont.values())) - 1
    mytrain = np.hstack((mytrain, (mytrain[:, 1] + mytrain[:, 2]).reshape([-1, 1])))
    column_names_count = ["num_baseA_loc_-4to4", "num_baseC_loc_-4to4", "num_baseG_loc_-4to4",
                         "num_baseT_loc_-4to4", "num_baseCG_loc_-4to4"]
    return pd.DataFrame(mytrain, columns=column_names_count)

def get_5bases_content(tempdata: pd.DataFrame) -> pd.DataFrame:
    """Count A, C, G, T, and CG in 5-base segments (positions -2 to 2)."""
    mytrain = np.zeros([len(tempdata), 4])
    for ind_, row in tempdata.iterrows():
        cont = Counter('ACGT' + row['segment'][2:7])
        mytrain[ind_, :] = np.array(list(cont.values())) - 1
    mytrain = np.hstack((mytrain, (mytrain[:, 1] + mytrain[:, 2]).reshape([-1, 1])))
    column_names_count = ["num_baseA_loc_-2to2", "num_baseC_loc_-2to2", "num_baseG_loc_-2to2",
                         "num_baseT_loc_-2to2", "num_baseCG_loc_-2to2"]
    return pd.DataFrame(mytrain, columns=column_names_count)

def get_3bases_content(tempdata: pd.DataFrame) -> pd.DataFrame:
    """Count A, C, G, T, and CG in 3-base segments (positions -1 to 1)."""
    mytrain = np.zeros([len(tempdata), 4])
    for ind_, row in tempdata.iterrows():
        cont = Counter('ACGT' + row['segment'][3:6])
        mytrain[ind_, :] = np.array(list(cont.values())) - 1
    mytrain = np.hstack((mytrain, (mytrain[:, 1] + mytrain[:, 2]).reshape([-1, 1])))
    column_names_count = ["num_baseA_loc_-1to1", "num_baseC_loc_-1to1", "num_baseG_loc_-1to1",
                         "num_baseT_loc_-1to1", "num_baseCG_loc_-1to1"]
    return pd.DataFrame(mytrain, columns=column_names_count)

def add_ggttccaa_columns(df: pd.DataFrame, prefix: str, colnames: str) -> pd.DataFrame:
    """Add binary columns for GG, TT, CC, AA in positions 3-4."""
    gg_col = pd.Series([0] * len(df), name=f'{prefix}_GG')
    tt_col = pd.Series([0] * len(df), name=f'{prefix}_TT')
    cc_col = pd.Series([0] * len(df), name=f'{prefix}_CC')
    aa_col = pd.Series([0] * len(df), name=f'{prefix}_AA')

    for idx, row in df.iterrows():
        base_3_4 = row[colnames][2:4]
        if base_3_4 == 'GG':
            gg_col[idx] = 1
        elif base_3_4 == 'TT':
            tt_col[idx] = 1
        elif base_3_4 == 'CC':
            cc_col[idx] = 1
        elif base_3_4 == 'AA':
            aa_col[idx] = 1

    return pd.concat([gg_col, tt_col, cc_col, aa_col], axis=1)

def produce_raw_data(samplename: str, file_name: str, datadir: str, outdir: str, isotype: str) -> pd.DataFrame:
    """Load and preprocess raw data, removing duplicates and invalid entries."""
    old_columns = ['read_id', 'vallele', 'ref_base', 'mut_base', 'ref_pos', 'query_pos_f',
                   'query_pos_r', 'query_pos_rate', 'FR1-FR3_len', 'Region', 'mut_base_quality',
                   'up_down_base', 'FR1-FR3_SHM', 'FR1-FR3_SHM_rate', 'up_down_SHM', 'Flag',
                   'ref_base_f1', 'ref_base_r1', 'PosType', 'MutType', 'ref_segment']
    try:
        alldata = pd.read_csv(f'{datadir}/{samplename}/Raw_{isotype}/{file_name}', sep='\t', usecols=old_columns)
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {datadir}/{samplename}/Raw_{isotype}/{file_name}")

    alldata = alldata.loc[alldata.query_pos_f > 24].reset_index(drop=True)
    alldata = alldata.loc[~alldata['up_down_base'].str.contains("N")]
    remove_read = list(set(old_columns) - set(['read_id']))
    remove_read_flag = list(set(old_columns) - set(['read_id', 'Flag']))

    alldata.drop_duplicates(subset=remove_read, keep='first', inplace=True)
    alldata.drop_duplicates(subset=remove_read_flag, keep=False, inplace=True)
    return alldata.reset_index(drop=True)

def create_features(train_raw: pd.DataFrame) -> pd.DataFrame:
    """Generate features from raw data, including base positions, 3D features, and nucleotide counts."""
    train = train_raw.copy()
    train_base = posi_base(train)
    train_3d_c = get_3d_data(train)
    train_acgt_count_9 = get_9bases_content(train)
    train_acgt_count_5 = get_5bases_content(train)
    train_acgt_count_3 = get_3bases_content(train)
    train_ref_ggttccaa = add_ggttccaa_columns(train, 'ref', 'ref_segment')
    train_mut_ggttccaa = add_ggttccaa_columns(train, 'mut', 'segment')

    add_train = pd.concat([train_base, train_3d_c, train_acgt_count_9, train_acgt_count_5,
                           train_acgt_count_3, train_ref_ggttccaa, train_mut_ggttccaa], axis=1)
    train_raw_features = train_raw.drop(columns=["read_id", "vallele", 'segment', 'ref_segment']).copy()
    all_train = pd.concat([add_train, train_raw_features], axis=1)

    all_train2 = reduce_mem_usage(all_train, verbose=True)
    new_columns = sorted(list(all_train2.columns))
    all_train2 = all_train2[new_columns]
    print('all_raw_data', all_train2.shape)
    return all_train2

def get_iden_num_flag_mix(alldata: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into balanced train and test sets based on Flag values."""
    data_neg = alldata.loc[alldata['Flag'] == 0]
    data_posi = alldata.loc[alldata['Flag'] == 1]
    
    if len(data_posi) >= len(data_neg):
        num_posi = list(range(len(data_posi)))
        random.seed(2046)
        random.shuffle(num_posi)
        num_posi = num_posi[:len(data_neg)]
        data_posi = data_posi.iloc[num_posi, :]
    else:
        num_neg = list(range(len(data_neg)))
        random.seed(2046)
        random.shuffle(num_neg)
        num_neg = num_neg[:len(data_posi)]
        data_neg = data_neg.iloc[num_neg, :]

    num_test = list(range(len(data_posi)))
    random.seed(2046)
    random.shuffle(num_test)
    print(len(data_posi))
    test_posi = data_posi.iloc[num_test[:int(len(data_posi) * 0.2)]]
    train_posi = data_posi.iloc[num_test[int(len(data_posi) * 0.2):]]
    test_neg = data_neg.iloc[num_test[:int(len(data_neg) * 0.2)]]
    train_neg = data_neg.iloc[num_test[int(len(data_neg) * 0.2):]]

    train = pd.concat([train_posi, train_neg])
    test = pd.concat([test_posi, test_neg])
    return train, test

def main(samplename: str, file_name: str, datadir: str, outdir: str, isotype: str) -> None:
    """Main function to process data and generate feature files."""
    try:
        all_data = produce_raw_data(samplename, file_name, datadir, outdir, isotype)
        print(all_data.shape)
        
        all_data.rename(columns={'up_down_base': 'segment', 'up_down_SHM': 'segment_SHM'}, inplace=True)
        all_non_oe = create_features(all_data)
        
        all_columns = list(all_non_oe.columns)
        remove_flag_columns = list(set(all_columns) - set(['Flag']))
        
        all_non_oe.drop_duplicates(subset=all_columns, keep='first', inplace=True)
        print('all_non_oe', all_non_oe.shape)
        all_non_oe.drop_duplicates(subset=remove_flag_columns, keep=False, inplace=True)
        print('all_non_oe', all_non_oe.shape)
        all_non_oe = all_non_oe.reset_index(drop=True)
        
        train, test = get_iden_num_flag_mix(all_non_oe)
        xtrain = train.reset_index(drop=True)
        xtest = test.reset_index(drop=True)
        
        output_dir = f'{outdir}/{samplename}/{isotype}/{new_features}'
        xtrain.to_csv(f'{output_dir}/Xtrain_CreateFeatures.csv', sep="\t", index=False)
        xtest.to_csv(f'{output_dir}/Xtest_CreateFeatures.csv', sep="\t", index=False)
    except Exception as e:
        raise RuntimeError(f"Error in main function: {str(e)}")

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        file_name = sys.argv[2]
        datadir = sys.argv[3]
        outdir = sys.argv[4]
        isotype = sys.argv[5]
        new_features = 'featuresCreation'
        os.makedirs(f'{outdir}/{samplename}/{isotype}/{new_features}', exist_ok=True)
        main(samplename, file_name, datadir, outdir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, file_name, datadir, outdir, isotype")
    # samplename = 'BCR-Donor05-Pre_VAX1'
    # file_name = 'ReAddClone.model2.SHM.txt'
    # datadir = '/share/home/zhuyan/Ab_Vaccine/0.BulkData/0.Sample'
    # outdir = '/share/home/xiaofanshu/project/zebrafish_mut_machine_l/231206_human_retain'
    # isotype = 'IgA'
    # new_features = 'featuresCreation'
    # os.makedirs(f'{outdir}/{samplename}/{isotype}/{new_features}', exist_ok=True)
    # main(samplename, file_name, datadir, outdir, isotype)
