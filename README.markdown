# Antibody Repertoire Sequencing Data Analysis Pipeline

This repository contains a pipeline for processing and analyzing antibody repertoire sequencing data. The pipeline processes sequencing data to identify mutations, filter features, build machine learning models, and classify uncertain datasets for downstream clonal analysis. Below is a detailed guide to the scripts and their usage.

## Prerequisites

### Python Environment
The pipeline requires Python 3.9 and specific library versions for compatibility. Ensure the following dependencies are installed:

#### Validate Environment
Check installed package versions:
```bash
pip show numpy pandas scikit-learn xgboost catboost lightgbm joblib
```

Install compatible versions if needed:
```bash
pip install numpy==1.21.6 pandas==1.3.5 scikit-learn==0.20.4 xgboost==1.4.2 catboost==0.26.1 lightgbm==3.2.1 joblib==1.0.1
```

Alternatively, create a Conda environment:
```bash
conda create -n my_env python=3.9 numpy=1.21.6 pandas=1.3.5 scikit-learn=0.20.4 xgboost=1.4.2 catboost=0.26.1 lightgbm==3.2.1 joblib==1.0.1
conda activate my_env
```

## Pipeline Overview

The pipeline consists of eight Python scripts, each performing a specific step in the analysis of antibody repertoire sequencing data. Below is a description of each script, including its purpose and usage.

### 1. Feature Extraction
Extracts features from aligned consensus sequences and their constituent reads based on IMGT germline references. 

**Command:**
```bash
python 1.Extract_features.py samplename file_name datadir outdir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `file_name`: Input file containing sequencing data.
- `datadir`: Directory containing input data.
- `outdir`: Output directory for extracted features.
- `isotype`: Antibody isotype (e.g., IgM, IgG).

**Output:**
Feature files containing sequence composition, DNA structure, Phred quality scores, SHM frequency, mutation location, germline reference nucleotides, hotspot/coldspot motifs, upstream homopolymers, and variant impact.

### 2. Feature Transformation
Transforms selected categorical features into one-hot encoded features and generates derived variables.

**Command:**
```bash
python 2.Transform_features.py samplename outdir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `outdir`: Directory containing extracted features and for output.
- `isotype`: Antibody isotype.

**Output:**
Transformed feature files with one-hot encoded and derived features.

### 3. Feature Filtering
Filters discrete and continuous features using Chi-square, ANOVA, and mutual information, combining the results into a consolidated feature library.

**Command:**
```bash
python 3.Filter_features.py samplename outdir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `outdir`: Directory containing transformed features and for output.
- `isotype`: Antibody isotype.

**Output:**
Filtered feature set for model construction.

### 4. Model Construction and Prediction
Builds and evaluates machine learning models using the filtered feature set and performs predictions.

**Command:**
```bash
python 4.Predict.py samplename outdir isotype model_name
```

**Arguments:**
- `samplename`: Sample identifier.
- `outdir`: Directory containing filtered features and for output.
- `isotype`: Antibody isotype.
- `model_name`: Name of the model to use.

**Output:**
Trained model files and prediction results.

### 5. Model Fusion
Combines predictions from multiple models to improve accuracy.

**Command:**
```bash
python 5.Fusion.py samplename outdir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `outdir`: Directory containing model predictions and for output.
- `isotype`: Antibody isotype.

**Output:**
Fused prediction results.

### 6. Prediction on Uncertain Datasets
Uses the optimized model to classify mismatched bases in uncertain datasets (Singleton, Inconsistent doubleton, Uniform doubleton, Multiton).

**Command:**
```bash
python 6.Predict_uncertain_data.py samplename outdir isotype model_dir
```

**Arguments:**
- `samplename`: Sample identifier.
- `outdir`: Output directory for predictions.
- `isotype`: Antibody isotype.
- `model_dir`: Directory containing the trained model.

**Output:**
Classified uncertain dataset predictions.

### 7. Obtain Recalled Data
Analyzes predictions from uncertain datasets to identify reads without sequencing errors and reads where all mismatched bases are predicted as mutations.

**Command:**
```bash
python 7.Obtain_recalled_data.py samplename datadir outdir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `datadir`: Directory containing uncertain dataset predictions.
- `outdir`: Output directory for recalled data.
- `isotype`: Antibody isotype.

**Output:**
Recalled reads for further analysis.

### 7.2. Recall Statistics
Calculates recall statistics for uncertain datasets and filters recalled reads based on UMI group support.

**Command:**
```bash
python 7.2Recall_statistics.py samplename recall_dir datadir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `recall_dir`: Directory containing recalled and discarded read-ID files and for output.
- `datadir`: Directory containing raw input data.
- `isotype`: Antibody isotype.

**Output:**
Recall statistics and filtered recalled-read records.

### 8. Data Classification for Clonal Analysis
Classifies recalled reads for clonal construction, handling singletons, uniform doubletons, and multitons, while excluding inconsistent doubletons.

**Command:**
```bash
python 8.Classify_data.py samplename outdir datadir recall_dir isotype
```

**Arguments:**
- `samplename`: Sample identifier.
- `outdir`: Output directory for classified data.
- `datadir`: Directory containing input data.
- `recall_dir`: Directory containing recalled data.
- `isotype`: Antibody isotype.

**Output:**
Classified data ready for clonal construction.

## Data Processing Overview

The pipeline processes raw paired-end reads using the DUMPArts protocol, merging reads with PEAR, identifying barcodes and primers, and grouping reads by UMIs. Features are extracted from aligned consensus sequences, transformed, and filtered to build robust machine learning models. These models classify uncertain datasets, and the results are processed to generate recalled reads for clonal analysis.

## Notes
- Ensure all input files are in the correct format as specified in the DUMPArts protocol.
- The pipeline assumes compatibility with scikit-learn 0.20.4 and specific versions of XGBoost, CatBoost, and LightGBM.

