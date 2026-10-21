import os
import random
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 2046
TEST_RATIO = 0.2
DEFAULT_FEATURE_DIR = 'featuresCreation'

BASES: Tuple[str, ...] = ('A', 'C', 'G', 'T')

DINUC_3D_PARAMS: Dict[str, List[float]] = {
    'AA': [0.026, 0.038, 0.020, 1.69, 2.26, 7.65], 'AT': [0.033, 0.036, 0.022, 1.03, 3.83, 9.07],
    'AC': [0.036, 0.038, 0.023, 1.32, 3.03, 8.93], 'AG': [0.031, 0.037, 0.019, 1.46, 2.03, 7.08],
    'TT': [0.026, 0.038, 0.020, 1.69, 2.26, 7.65], 'TA': [0.017, 0.018, 0.016, 0.72, 1.20, 6.23],
    'TC': [0.025, 0.038, 0.020, 1.32, 1.93, 8.56], 'TG': [0.016, 0.025, 0.017, 1.07, 1.78, 6.38],
    'CC': [0.026, 0.042, 0.019, 1.43, 1.65, 8.04], 'CA': [0.016, 0.025, 0.017, 1.07, 1.78, 6.38],
    'CG': [0.014, 0.026, 0.016, 1.08, 2.00, 6.23], 'CT': [0.031, 0.037, 0.019, 1.46, 2.03, 7.08],
    'GG': [0.026, 0.042, 0.019, 1.43, 1.65, 8.04], 'GA': [0.025, 0.038, 0.020, 1.32, 1.93, 8.56],
    'GC': [0.025, 0.036, 0.026, 1.20, 2.61, 9.53], 'GT': [0.036, 0.038, 0.023, 1.32, 3.03, 8.93],
}

STRUCTURAL_FEATURES: Tuple[str, ...] = ("twist", "tilt", "roll", "shift", "slide", "rise")

RAW_COLUMNS: List[str] = [
    'read_id', 'vallele', 'ref_base', 'mut_base', 'ref_pos', 'query_pos_f',
    'query_pos_r', 'query_pos_rate', 'FR1-FR3_len', 'Region', 'mut_base_quality',
    'up_down_base', 'FR1-FR3_SHM', 'FR1-FR3_SHM_rate', 'up_down_SHM', 'Flag',
    'ref_base_f1', 'ref_base_r1', 'PosType', 'MutType', 'ref_segment',
]

DEDUP_ID_COLUMNS: List[str] = [c for c in RAW_COLUMNS if c != 'read_id']
DEDUP_ID_FLAG_COLUMNS: List[str] = [c for c in RAW_COLUMNS if c not in ('read_id', 'Flag')]

BASE_LOC_COLUMNS: List[str] = [f'base_loc_{i}' for i in range(-4, 5) if i != 0]

DINUC_3D_COLUMNS: List[str] = [
    f"{feat}_loc_{a}{b}"
    for a, b in zip(range(-4, 4), range(-3, 5))
    for feat in STRUCTURAL_FEATURES
]

HOMOPOLYMER_DINUCS: Tuple[str, ...] = ('GG', 'TT', 'CC', 'AA')


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024 ** 2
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
    end_mem = df.memory_usage().sum() / 1024 ** 2
    if verbose:
        print(f'Mem. usage decreased to {end_mem:.2f} Mb ({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')
    return df


def extract_position_bases(segments: pd.Series) -> pd.DataFrame:
    records = segments.apply(list)
    base_df = pd.DataFrame(records.tolist(),
                           columns=[f'base_loc_{i}' for i in range(-4, 5)],
                           index=segments.index)
    return base_df.drop(columns=["base_loc_0"])


def encode_3d_structure(segments: pd.Series) -> pd.DataFrame:
    def encode(seq: str) -> np.ndarray:
        dinucs = [seq[i:i + 2] for i in range(len(seq) - 1)]
        return np.array([DINUC_3D_PARAMS[d] for d in dinucs]).reshape(-1)

    matrix = np.vstack(segments.apply(encode).to_numpy())
    return pd.DataFrame(matrix, columns=DINUC_3D_COLUMNS, index=segments.index)


def count_base_composition(segments: pd.Series, loc_label: str) -> pd.DataFrame:
    counts = np.column_stack([segments.str.count(b) for b in BASES]).astype(np.float64)
    cg_total = counts[:, [1, 2]].sum(axis=1, keepdims=True)
    counts = np.hstack([counts, cg_total])
    column_names = [f"num_base{b}_loc_{loc_label}" for b in BASES]
    column_names.append(f"num_baseCG_loc_{loc_label}")
    return pd.DataFrame(counts, columns=column_names, index=segments.index)


def add_homopolymer_dinuc_flags(df: pd.DataFrame, prefix: str, column: str) -> pd.DataFrame:
    dinuc = df[column].str[2:4]
    flags = {f'{prefix}_{nn}': (dinuc == nn).astype(np.int64) for nn in HOMOPOLYMER_DINUCS}
    return pd.DataFrame(flags, index=df.index)


def load_raw_data(samplename: str, file_name: str, datadir: str, isotype: str) -> pd.DataFrame:
    input_path = os.path.join(datadir, samplename, f'Raw_{isotype}', file_name)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = pd.read_csv(input_path, sep='\t', usecols=RAW_COLUMNS)
    data = data.loc[data['query_pos_f'] > 24].reset_index(drop=True)
    data = data.loc[~data['up_down_base'].str.contains("N")]
    data = data.drop_duplicates(subset=DEDUP_ID_COLUMNS, keep='first')
    data = data.drop_duplicates(subset=DEDUP_ID_FLAG_COLUMNS, keep=False)
    return data.reset_index(drop=True)


def build_feature_table(raw: pd.DataFrame) -> pd.DataFrame:
    engineered = pd.concat([
        extract_position_bases(raw['segment']),
        encode_3d_structure(raw['segment']),
        count_base_composition(raw['segment'], '-4to4'),
        count_base_composition(raw['segment'].str[2:7], '-2to2'),
        count_base_composition(raw['segment'].str[3:6], '-1to1'),
        add_homopolymer_dinuc_flags(raw, 'ref', 'ref_segment'),
        add_homopolymer_dinuc_flags(raw, 'mut', 'segment'),
    ], axis=1)

    raw_features = raw.drop(columns=["read_id", "vallele", 'segment', 'ref_segment']).copy()
    combined = pd.concat([engineered, raw_features], axis=1)

    combined = reduce_mem_usage(combined, verbose=True)
    combined = combined[sorted(combined.columns)]
    print('all_raw_data', combined.shape)
    return combined


def _downsample(df: pd.DataFrame, target_size: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    indices = list(range(len(df)))
    random.seed(seed)
    random.shuffle(indices)
    return df.iloc[indices[:target_size], :]


def balanced_train_test_split(data: pd.DataFrame,
                              seed: int = RANDOM_SEED,
                              test_ratio: float = TEST_RATIO
                              ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    negatives = data.loc[data['Flag'] == 0]
    positives = data.loc[data['Flag'] == 1]

    if len(positives) >= len(negatives):
        positives = _downsample(positives, len(negatives), seed)
    else:
        negatives = _downsample(negatives, len(positives), seed)

    order = list(range(len(positives)))
    random.seed(seed)
    random.shuffle(order)
    print(len(positives))

    n_test = int(len(positives) * test_ratio)
    test_idx, train_idx = order[:n_test], order[n_test:]

    train = pd.concat([positives.iloc[train_idx], negatives.iloc[train_idx]])
    test = pd.concat([positives.iloc[test_idx], negatives.iloc[test_idx]])
    return train, test


def main(samplename: str, file_name: str, datadir: str, outdir: str, isotype: str,
         feature_dir: str = DEFAULT_FEATURE_DIR) -> None:
    all_data = load_raw_data(samplename, file_name, datadir, isotype)
    print(all_data.shape)

    all_data = all_data.rename(columns={'up_down_base': 'segment', 'up_down_SHM': 'segment_SHM'})
    features = build_feature_table(all_data)

    features = features.drop_duplicates(subset=list(features.columns), keep='first')
    print('all_non_oe', features.shape)
    no_flag_columns = [c for c in features.columns if c != 'Flag']
    features = features.drop_duplicates(subset=no_flag_columns, keep=False)
    print('all_non_oe', features.shape)
    features = features.reset_index(drop=True)

    train, test = balanced_train_test_split(features)
    xtrain = train.reset_index(drop=True)
    xtest = test.reset_index(drop=True)

    output_dir = os.path.join(outdir, samplename, isotype, feature_dir)
    os.makedirs(output_dir, exist_ok=True)
    xtrain.to_csv(os.path.join(output_dir, 'Xtrain_CreateFeatures.csv'), sep="\t", index=False)
    xtest.to_csv(os.path.join(output_dir, 'Xtest_CreateFeatures.csv'), sep="\t", index=False)


if __name__ == '__main__':
    if len(sys.argv) != 6:
        raise ValueError("Missing command-line arguments: samplename, file_name, datadir, outdir, isotype")
    samplename, file_name, datadir, outdir, isotype = sys.argv[1:6]
    main(samplename, file_name, datadir, outdir, isotype)
