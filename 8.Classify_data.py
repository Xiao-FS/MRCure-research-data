import pandas as pd
import os
import sys

def get_group_size(raw_df, n):
    group_list = []
    for (umi5, umi3), umi_group in raw_df.groupby(['UMI5', 'UMI3']):
        group_size = umi_group.shape[0]
        umi_group['Size'] = group_size
        
        if 3 <= group_size < n:
            flag = 'Multiple'
        elif group_size == 2:
            flag = 'Double'
        elif group_size == 1:
            flag = 'Single'
        else:
            flag = 'Normal'
        
        umi_group['UMInum_flag'] = flag
        group_list.append(umi_group)

    return pd.concat(group_list, ignore_index=True)

def main(recall_dir, samplename, isotype, outdir):
    uncertain_without_error = pd.read_csv(
        os.path.join(recall_dir, samplename, isotype, 'uncertain_without_error_file.csv'),
        sep="\t",
        usecols=['SeqId']
    )
    recalled_uminum_filtered = pd.read_csv(
        os.path.join(recall_dir, samplename, isotype, 'all_recalled_Uminum_filtered_read_id.csv'),
        sep="\t",
        usecols=['read_id']
    ).rename(columns={'read_id': 'SeqId'})

    all_seqs = pd.concat([uncertain_without_error, recalled_uminum_filtered], axis=0, ignore_index=True)

    ori = pd.read_csv(
        os.path.join(datadir, samplename, f'{isotype}.txt'),
        sep='\t'
    )
    ori = get_group_size(ori, 5)
    filtered_df = ori[ori['SeqId'].isin(all_seqs['SeqId'])].copy()
    filtered_df = filtered_df[~filtered_df['Sequence'].str.contains('N')]

    filtered_df_numM = filtered_df[filtered_df['UMInum_flag'] == 'Multiple'].reset_index(drop=True)
    filtered_df_num2 = filtered_df[filtered_df['UMInum_flag'] == 'Double']
    filtered_df_num1 = filtered_df[filtered_df['UMInum_flag'] == 'Single']

    filtered_df_num2_duplicated_rows = filtered_df_num2.duplicated(subset=['UMI5', 'UMI3', 'Sequence'], keep=False)
    filtered_df_num2_non = filtered_df_num2[~filtered_df_num2_duplicated_rows].reset_index(drop=True)
    filtered_df_num2_dup = filtered_df_num2[filtered_df_num2_duplicated_rows].drop_duplicates(
        subset=['UMI5', 'UMI3', 'Sequence']
    ).reset_index(drop=True)

    all_recalled_s = pd.concat([filtered_df_num1, filtered_df_num2_dup], ignore_index=True)
    all_recalled_s.to_csv(
        os.path.join(outdir, samplename, isotype, 'recalled_single_reads_for_clones.csv'),
        sep="\t",
        index=False
    )
    filtered_df_numM.to_csv(
        os.path.join(outdir, samplename, isotype, 'recalled_multiple_reads_for_clones.csv'),
        sep="\t",
        index=False
    )

if __name__ == '__main__':
    if len(sys.argv) != 6:
        print("Usage: python script.py samplename outdir datadir recall_dir isotype")
        sys.exit(1)
    
    samplename = sys.argv[1]
    outdir = sys.argv[2]
    datadir = sys.argv[3]
    recall_dir = sys.argv[4]
    isotype = sys.argv[5]
    
    
    os.makedirs(os.path.join(outdir, samplename, isotype), exist_ok=True)
    main(recall_dir, samplename, isotype, outdir)
