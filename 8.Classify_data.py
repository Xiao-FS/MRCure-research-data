import os
import sys

import pandas as pd

DEFAULT_MIN_GROUP_SIZE = 5

UNCERTAIN_NO_ERROR_FILE = 'uncertain_without_error_file.csv'
UNCERTAIN_NO_ERROR_USECOLS = ['SeqId']
RECALLED_FILTERED_FILE = 'all_recalled_Uminum_filtered_read_id.csv'
RECALLED_FILTERED_USECOLS = ['read_id']

OUTPUT_SINGLE_READS = 'recalled_single_reads_for_clones.csv'
OUTPUT_MULTIPLE_READS = 'recalled_multiple_reads_for_clones.csv'

def assign_um_num_flags(raw_df: pd.DataFrame, min_group_size: int) -> pd.DataFrame:
    group_list = []
    for (umi5, umi3), umi_group in raw_df.groupby(['UMI5', 'UMI3']):
        group_size = umi_group.shape[0]
        umi_group['Size'] = group_size

        if 3 <= group_size < min_group_size:
            flag = 'Multiple'
        elif group_size == 2:
            flag = 'Double'
        elif group_size == 1:
            flag = 'Single'
        else:
            flag = 'Normal'
        umi_group['UMInum_flag'] = flag
        group_list.append(umi_group)

    return pd.concat(group_list)

def load_recall_seq_ids(recall_dir: str, samplename: str, isotype: str) -> pd.Series:
    base = os.path.join(recall_dir, samplename, isotype)

    path1 = os.path.join(base, UNCERTAIN_NO_ERROR_FILE)
    if not os.path.exists(path1):
        raise FileNotFoundError(path1)
    uncertain_without_error = pd.read_csv(path1, sep='\t', usecols=UNCERTAIN_NO_ERROR_USECOLS)

    path2 = os.path.join(base, RECALLED_FILTERED_FILE)
    if not os.path.exists(path2):
        raise FileNotFoundError(path2)
    recalled_filtered = pd.read_csv(path2, sep='\t', usecols=RECALLED_FILTERED_USECOLS)
    recalled_filtered = recalled_filtered.rename(columns={'read_id': 'SeqId'})

    return pd.concat([uncertain_without_error, recalled_filtered], axis=0)['SeqId']

def main(samplename: str, outdir: str, datadir: str, recall_dir: str, isotype: str,
         min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> None:
    output_dir = os.path.join(outdir, samplename, isotype)
    os.makedirs(output_dir, exist_ok=True)

    all_seq_ids = load_recall_seq_ids(recall_dir, samplename, isotype)

    ori_path = os.path.join(datadir, samplename, f'{isotype}.txt')
    if not os.path.exists(ori_path):
        raise FileNotFoundError(ori_path)
    ori = pd.read_csv(ori_path, sep='\t')

    flagged = assign_um_num_flags(ori, min_group_size)
    filtered_df = flagged[flagged['SeqId'].isin(all_seq_ids)]
    filtered_df = filtered_df[~filtered_df['Sequence'].str.contains('N')]

    filtered_df_numM = filtered_df[filtered_df.UMInum_flag == 'Multiple'].reset_index(drop=True)
    filtered_df_num2 = filtered_df[filtered_df.UMInum_flag == 'Double']
    filtered_df_num1 = filtered_df[filtered_df.UMInum_flag == 'Single']

    num2_dup_mask = filtered_df_num2.duplicated(subset=['UMI5', 'UMI3', 'Sequence'], keep=False)
    filtered_df_num2_dup = (filtered_df_num2[num2_dup_mask]
                            .drop_duplicates(subset=['UMI5', 'UMI3', 'Sequence'])
                            .reset_index(drop=True))

    all_recalled_s = pd.concat([filtered_df_num1, filtered_df_num2_dup]).reset_index(drop=True)
    all_recalled_s.to_csv(os.path.join(output_dir, OUTPUT_SINGLE_READS), sep='\t', index=False)
    filtered_df_numM.to_csv(os.path.join(output_dir, OUTPUT_MULTIPLE_READS), sep='\t', index=False)

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        outdir = sys.argv[2]
        datadir = sys.argv[3]
        recall_dir = sys.argv[4]
        isotype = sys.argv[5]

        main(samplename, outdir, datadir, recall_dir, isotype)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, outdir, datadir, recall_dir, isotype")
