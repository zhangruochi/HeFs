# CFS (Conditional Feature Selection) Framework

This framework implements a two-stage feature selection approach for finding complementary helper features given a set of conditional features.

## Overview

The CFS framework consists of two main stages:
1. **Finding Conditional Features**: Generate conditional features using various feature selection methods
2. **Helper Feature Selection**: Use genetic algorithm to find optimal helper features

## Preprocessing: ReliefF Feature Filtering

### Purpose
- Perform preliminary feature filtering to reduce the feature space
- Remove irrelevant features before the main feature selection process
- This is a preprocessing step and not part of the core algorithm

### Usage
```bash
python ReliefF.py
```

### Output
- Filtered feature set for subsequent stages

## Stage 1: Finding Conditional Features

### Purpose
- Generate conditional features using multiple feature selection algorithms
- Create conditional feature sets that will be used as the foundation for helper feature selection

### File: `coref_detector_fixednum.py`

#### Available Feature Selection Methods:
1. **Statistical Tests**:
   - `t_test_feature_selection`: T-test for feature significance
   - `u_test_feature_selection`: Mann-Whitney U test for distribution differences

2. **Regularization Methods**:
   - `lasso_feature_selection`: L1 regularization (Lasso)
   - `ridge_feature_selection`: L2 regularization (Ridge)

3. **Tree-based Methods**:
   - `decision_tree_feature_selection`: Decision Tree feature importance
   - `random_forest_feature_selection`: Random Forest feature importance

4. **Wrapper Methods**:
   - `rfe_feature_selection`: Recursive Feature Elimination

5. **Information Theory**:
   - `mutual_info_feature_selection`: Mutual Information scores
   - `correlation_feature_selection`: Pearson Correlation

#### Usage
```bash
python coref_detector_fixednum.py
```

#### Configuration
- **Feature Number Selection**: Automatically determined based on dataset size:
  - ≤20 features: 5 conditional features
  - ≤200 features: 10 conditional features
  - >200 features: 20 conditional features

#### Output
- Conditional feature sets saved in `./results/coref/` directory
- Files named as: `features_{dataset_name}_{method}_{timestamp}.csv`

## Stage 2: Helper Feature Selection

### Purpose
- Use genetic algorithm to find optimal helper features that complement the conditional features
- Optimize for both accuracy and feature complementarity

### File: `helper_detector.py`

#### Key Features:
1. **Multi-objective Optimization**:
   - Objective 1: Classification accuracy
   - Objective 2: Feature complementarity (based on mutual information)

2. **Genetic Algorithm Components**:
   - **Population Initialization**: 
     - Intelligent initialization with biased random ratios
     - Random initialization option
   - **Selection**: Pareto-based selection (NSGA-II/NSGA-III)
   - **Crossover**: Single-point crossover
   - **Mutation**: 
     - Intelligent mutation with ratio control
     - Random mutation option
   - **Replacement**: Pareto-based replacement strategy

3. **Evaluation Metrics**:
   - Cross-validation accuracy using K-Nearest Neighbors
   - Complementarity score based on mutual information
   - Population diversity tracking

#### Usage
```bash
python helper_detector.py
```

#### Key Parameters:
- `num_generations`: Number of GA generations (default: 100)
- `group_size`: Population size (default: 30)
- `parent_ratio`: Ratio of parents for selection (default: 0.3)
- `min_mutate_ratio`/`max_mutate_ratio`: Mutation ratio bounds
- `acc_comp_weight`: Weight for complementarity in fitness
- `pareto`: Use Pareto selection (default: True)
- `nsga3`: Use NSGA-III algorithm (default: True)

#### Output
- Helper feature sets saved in `./results/helper/` directory
- Fitness scores and feature selections logged
- TensorBoard logs for monitoring (optional)
- CSV files with detailed metrics and results

## File Structure
