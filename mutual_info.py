import pandas as pd
import numpy as np
from sklearn.metrics import mutual_info_score
from helper_gene_nsga3.helper_detector import discretize_features 
from utils import load_data_full
from helper_gene_nsga3.helper_detector import find_feature_files
from helper_gene_nsga3.helper_detector import process_feature_file

def precompute_mutual_info(X):
    n_features = X.shape[1]
    # Create mutual information matrix
    mi_matrix = np.zeros((n_features, n_features))
    # Discretize all features in advance
    discretized_features = {
        i: discretize_features(X[:, i]) for i in range(n_features)
    }
    
    # Compute mutual information for all feature pairs
    for i in range(n_features):
        for j in range(i+1, n_features):
            mi = mutual_info_score(
                discretized_features[i],
                discretized_features[j]
            )
            mi_matrix[i,j] = mi
            mi_matrix[j,i] = mi
    
    return mi_matrix

mi_matrix = None

def initialize_mi_matrix(X):
    """Initialize mutual information matrix"""
    global mi_matrix
    mi_matrix = precompute_mutual_info(X)

if __name__ == "__main__":
    datasets = [
        'arcene'   
    ]
    for dataset in datasets:
        data_df, label_df = load_data_full(f"./data/gene_ex/{dataset}.csv")
        initialize_mi_matrix(data_df.values)
        print(mi_matrix)
        print(mi_matrix.shape)
        pd.DataFrame(mi_matrix).to_csv(f"./results/mi_matrix/{dataset}_mi_totaldata.csv", index=False, header=False)
