import glob
import os
import sys

import pandas as pd

DEFAULT_MIN_GROUP_SIZE = 5

SHM_FILE_PATTERN = 'DRC.raw_*.fasta.txt'
SHM_USECOLS = ['JSHM', 'SHM', 'SeqId']

DISCARD_MODEL_FILE = 'ReAddClone.Discard2.model.txt'
DISCARD_MODEL_USECOLS = ['read_id']

ALL_RECALLED_FILE = 'all_recalled_id.csv'
ALL_DISCARDED_FILE = 'all_discarded_id.csv'
DISCARDED_USECOLS = ['read_id']

OUTPUT_ALL_STATIS = 'all_statis.csv'
OUTPUT_UNCERTAIN_NO_ERROR = 'uncertain_without_error_file.csv'
OUTPUT_RECALLED_FILTERED = 'all_recalled_Uminum_filtered_read_id.csv'

def read_input(datadir: str, samplename: str, isotype: str) -> pd.DataFrame:
    path = os.path.join(datadir, samplename, f'{isotype}.txt')
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep='\t')

def assign_group_flags(raw_df: pd.DataFrame, min_group_size: int) -> pd.DataFrame:
    group_list = []
    for (umi5, umi3), umi_group in raw_df.groupby(['UMI5', 'UMI3']):
        group_size = umi_group.shape[0]
        umi_group['Size'] = group_size
        umi_group['Sequence_flag'] = 'uncertain' if group_size < min_group_size else 'Normal'
        group_list.append(umi_group)

    return pd.concat(group_list)

def load_no_error_records(datadir: str, samplename: str, isotype: str) -> pd.DataFrame:
    pattern = os.path.join(datadir, samplename, f'Raw_{isotype}', SHM_FILE_PATTERN)
    file_list = glob.glob(pattern)
    if not file_list:
        raise FileNotFoundError(f'未找到SHM记录文件: {pattern}')

    shm_file = pd.concat(
        (pd.read_csv(f, sep='\t', usecols=SHM_USECOLS) for f in file_list),
        ignore_index=True,
    )
    return shm_file[(shm_file['SHM'] == 0) & (shm_file['JSHM'] == 0)]

def load_discard_read_ids(datadir: str, samplename: str, isotype: str) -> pd.DataFrame:
    path = os.path.join(datadir, samplename, f'Raw_{isotype}', DISCARD_MODEL_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep='\t', usecols=DISCARD_MODEL_USECOLS)

def load_recall_files(recall_dir: str, samplename: str, isotype: str):
    base = os.path.join(recall_dir, samplename, isotype)
    recalled = pd.read_csv(os.path.join(base, ALL_RECALLED_FILE), sep='\t')
    discarded = pd.read_csv(os.path.join(base, ALL_DISCARDED_FILE), sep='\t', usecols=DISCARDED_USECOLS)
    return recalled, discarded

def main(samplename: str, recall_dir: str, datadir: str, isotype: str,
         min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> None:
    output_dir = os.path.join(recall_dir, samplename, isotype)
    os.makedirs(output_dir, exist_ok=True)

    df_all = assign_group_flags(read_input(datadir, samplename, isotype), min_group_size)
    uncertain = df_all[df_all['Sequence_flag'] != 'Normal']
    retain = df_all[df_all['Sequence_flag'] == 'Normal']

    uncertain_num = uncertain.shape[0]
    retain_num = retain.shape[0]

    shm_no_error = load_no_error_records(datadir, samplename, isotype)
    uncertain_without_error = uncertain[uncertain.SeqId.isin(shm_no_error.SeqId)]
    uncertain_without_error_num = uncertain_without_error.shape[0]

    discard_read_ids = load_discard_read_ids(datadir, samplename, isotype)
    discard_read_ids = discard_read_ids.loc[discard_read_ids.read_id.isin(uncertain.SeqId)]
    uncertain_with_error_id_num = len(discard_read_ids['read_id'].unique())

    df_recalled, df_discarded = load_recall_files(recall_dir, samplename, isotype)

    recalled_in_uncertain = df_recalled[df_recalled.read_id.isin(uncertain.SeqId)]
    recalled_id_num = len(recalled_in_uncertain['read_id'].unique())

    discarded_in_uncertain = df_discarded[df_discarded.read_id.isin(uncertain.SeqId)]
    df_discarded_num = len(discarded_in_uncertain['read_id'].unique())

    data = {
        'uncertain_num': [uncertain_num],
        'real_uncertain_num': [uncertain_with_error_id_num + uncertain_without_error_num],
        'retain_num': [retain_num],
        'uncertain_without_error_num': [uncertain_without_error_num],
        'uncertain_with_error_id_num': [uncertain_with_error_id_num],
        'recalled_id_num': [recalled_id_num],
        'df_discarded_num': [df_discarded_num],
    }
    pd.DataFrame(data).to_csv(os.path.join(output_dir, OUTPUT_ALL_STATIS), sep='\t', index=False)

    uncertain_without_error.to_csv(os.path.join(output_dir, OUTPUT_UNCERTAIN_NO_ERROR), sep='\t', index=False)
    recalled_in_uncertain.to_csv(os.path.join(output_dir, OUTPUT_RECALLED_FILTERED), sep='\t', index=False)

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        recall_dir = sys.argv[2]
        datadir = sys.argv[3]
        isotype = sys.argv[4]

        
        main(samplename, recall_dir, datadir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, recall_dir, datadir, isotype")
