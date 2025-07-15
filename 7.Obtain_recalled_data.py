import sys
import os
import pandas as pd
import numpy as np
from typing import Tuple

def get_recalled(outdir: str, samplename: str, isotype: str, num: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Process prediction data to identify recalled and discarded IDs and save results."""
    try:
        df = pd.read_csv(f"{outdir}/{samplename}/{isotype}/{samplename}_discarded_predict.csv", sep='\t')
        
        # Add read_id_count column
        df = df.assign(read_id_count=1)
        
        # Aggregate by read_id
        id_sta = df.groupby('read_id')[['predict', 'read_id_count']].sum().reset_index()
        id_sta['error_rate'] = id_sta['predict'] / id_sta['read_id_count']
        
        # Merge with original columns
        dfuse = df[['Sequence_flag', 'clone_id', 'read_id']].drop_duplicates()
        id_sta_fi_result = id_sta.merge(dfuse, on='read_id', how='left')
        id_sta_fi_result = id_sta_fi_result.drop_duplicates(keep='first')
        
        # Split into discarded and recalled IDs
        discarded_id = id_sta_fi_result[id_sta_fi_result['predict'] > 0]
        recalled_id = id_sta_fi_result[id_sta_fi_result['predict'] == 0]
        
        # Calculate and save Sequence_flag percentages
        result_sample_name = f"{samplename}_{isotype}"
        result_sample_name_ori = f"{result_sample_name}_ori"
        
        all_flag_sum = id_sta_fi_result.groupby('Sequence_flag').size().reset_index(name=result_sample_name_ori)
        recalled_id_flag_sum = recalled_id.groupby('Sequence_flag').size().reset_index(name=result_sample_name)
        
        fi_sequence_flag_sum = recalled_id_flag_sum.merge(all_flag_sum, on='Sequence_flag', how='left')
        fi_sequence_flag_sum[f"{result_sample_name}_Percentage"] = (
            fi_sequence_flag_sum[result_sample_name] / fi_sequence_flag_sum[result_sample_name_ori]
        )
        
        os.makedirs(f"{outdir}/{samplename}/{isotype}", exist_ok=True)
        fi_sequence_flag_sum.to_csv(
            f"{outdir}/{samplename}/{isotype}/recalled_reads_isotypes_percentage.csv", sep="\t", index=False
        )
        
        # Sort and filter IDs
        recalled_id = recalled_id.sort_values(by=['read_id_count', 'clone_id'], ascending=False).reset_index(drop=True)
        top_num_recalled_id = recalled_id[(recalled_id['clone_id'] < num) & (recalled_id['clone_id'] >= 0)]
        
        discarded_id = discarded_id.sort_values(
            by=['error_rate', 'read_id_count', 'predict'], ascending=False
        ).reset_index(drop=True)
        top_num_discarded_id = discarded_id[(discarded_id['clone_id'] < num) & (discarded_id['clone_id'] >= 0)]
        
        # Save results
        recalled_id.to_csv(f"{outdir}/{samplename}/{isotype}/all_recalled_id.csv", sep="\t", index=False)
        top_num_recalled_id.to_csv(
            f"{outdir}/{samplename}/{isotype}/top{num}_recalled_id.csv", sep="\t", index=False
        )
        discarded_id.to_csv(f"{outdir}/{samplename}/{isotype}/all_discarded_id.csv", sep="\t", index=False)
        top_num_discarded_id.to_csv(
            f"{outdir}/{samplename}/{isotype}/top{num}_discarded_id.csv", sep="\t", index=False
        )
        
        return discarded_id, recalled_id
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Input file not found: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error in get_recalled: {str(e)}")

def main(datadir: str, samplename: str, outdir: str, isotype: str, file_name: str, num: int) -> None:
    """Process raw data and recalled IDs to generate final recalled ID list including primer errors."""
    try:
        discarded_id, recalled_id = get_recalled(outdir, samplename, isotype, num)
        
        # Load raw data
        alldata_ori = pd.read_csv(f"{datadir}/{samplename}/Raw_{isotype}/{file_name}", sep='\t')
        
        # Filter based on query_pos_f
        alldata = alldata_ori[alldata_ori['query_pos_f'] > 24].reset_index(drop=True)
        
        # Identify unique read_ids not in filtered data
        unique_values = alldata_ori[~alldata_ori['read_id'].isin(alldata['read_id'])]['read_id'].unique()
        total_recalled_id = np.union1d(recalled_id['read_id'].values, unique_values)
        
        # Save final recalled IDs
        pd.DataFrame({'read_id': total_recalled_id}).to_csv(
            f"{outdir}/{samplename}/{isotype}/{samplename}_all_recalled_ID_including_primerserror.csv",
            sep="\t",
            index=False
        )
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Input file not found: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error in main function: {str(e)}")

if __name__ == '__main__':
    try:
        samplename = sys.argv[1]
        datadir = sys.argv[2]
        outdir = sys.argv[3]
        isotype = sys.argv[4]
        


     
        
        
        file_name = 'ReAddClone.Discard2.model.txt'
        num = 5
        main(datadir, samplename, outdir, isotype, file_name, num)
    except IndexError:
        raise ValueError("Missing command-line arguments: samplename, datadir, outdir, isotype")
