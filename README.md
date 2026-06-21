# Machine Learning Downscaling of Water Balance Variables

Random Forest–based regression model for downscaling large-scale water balance model outputs (e.g., precipitation) to basin/sub-catchment scale. Developed as part of an M.Sc. thesis at the University of Tehran and supporting a journal manuscript currently in preparation.

## Overview

This script implements an automated Random Forest (bagged ensemble of regression trees) pipeline in MATLAB that:

- Splits input data into training (80%) and test (20%) sets
- Optimizes hyperparameters (number of learning cycles, minimum leaf size, maximum number of splits) via Bayesian optimization
- Iteratively searches for models that satisfy two acceptance criteria: training KGE > 0.6, and a generalization gap (train–test KGE difference relative to train KGE) below 25%
- Evaluates accepted models using multiple performance metrics: Kling–Gupta Efficiency (KGE), Nash–Sutcliffe Efficiency (NSE), R², Mean Squared Error (MSE), Normalized MSE, and Taylor Skill Score
- Computes out-of-bag permuted predictor importance to identify the most influential input features
- Saves the trained model, performance metrics, and feature importance to file for further analysis

## Requirements

- MATLAB (developed and tested in MATLAB R2021a or later)
- Statistics and Machine Learning Toolbox
- Parallel Computing Toolbox (optional, used for parallelized hyperparameter optimization)

## Usage

1. Place your input dataset as an Excel file (6 predictor columns + 1 target column) in the working directory.
2. Update the `excelFileName` variable to match your dataset.
3. Run the script. Accepted models, their performance metrics (`modelInfo.xlsx`), and feature importance scores (`feature_importance2*.xlsx`) will be saved automatically.

## Data

The dataset used in the original research is not included in this repository, as the associated journal manuscript is currently in preparation. The code is shared to document the methodology and modeling pipeline.

## Citation

If you use or reference this code, please cite:

> Soheili, M. *Downscaling Large-Scale Water Balance Model Variables Using Machine Learning* (M.Sc. thesis, University of Tehran, 2024). Journal manuscript in preparation.

## Author

Mohadese Soheili — M.Sc., Civil Engineering (Water Resources Engineering and Management), University of Tehran
