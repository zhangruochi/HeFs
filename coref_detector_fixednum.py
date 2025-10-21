from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import Lasso, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from scipy.stats import ttest_ind,mannwhitneyu
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np
from utils import load_data
from utils import load_data_full
import time
import os

def t_test_feature_selection(X, y, coref_num,dataset_name):
    """ Perform feature selection using t-test.
        This method evaluates the significance of the difference in means between two classes for each feature.
        args:
            X (pd.DataFrame): the feature matrix
            y (pd.Series): the target variable
            num_features (int): the number of features to select
        return:
            selected_features (list): list of selected feature indices
    """
    t_test = []
    df = X.merge(y, left_index=True, right_index=True)
    for col in X.columns:
        t_test.append(
            ttest_ind(df.loc[df["label"] == 2, col], df.loc[df["label"] == 1,
                                                            col]).pvalue)
    t_test = pd.Series(t_test, index=X.columns)
    index = np.argsort(abs(t_test))[:coref_num]

    selected_features = X.columns[index]

    output_dir = "./results/coref/"
    os.makedirs(output_dir, exist_ok=True) 

    file_name = f"features_{dataset_name}_ttest_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(os.path.join(output_dir, file_name), "w") as f:
        f.write("\n".join(selected_features.tolist()))

    # with open(
    #     "./results/coref/features_{dataset_name}_ttest_{}.csv".format(
    #         time.strftime("%Y%m%d_%H%M%S")), "w") as f:
    #     all_feature_names = selected_features.tolist()
    #     f.write("\n".join(all_feature_names))
        
    return selected_features,index




def lasso_feature_selection(X, y, coref_num,dataset_name):
    """ Perform feature selection using Lasso regression.
        This method applies L1 regularization to linear regression, encouraging sparsity in feature coefficients.
        args:
            X (pd.DataFrame): the feature matrix
            y (pd.Series): the target variable
            coref_num (int): the number of features to select
        return:
            selected_features (pd.Index): selected feature indices
            index (np.ndarray): indices of selected features
    """
    lasso = Lasso(alpha=0.1,random_state=42)
    lasso.fit(X, y)
    index = abs(lasso.coef_).argsort()[::-1][:coref_num]
    selected_features = X.columns[index]

    output_dir = "./results/coref/"
    os.makedirs(output_dir, exist_ok=True) 

    file_name = f"features_{dataset_name}_Lasso_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(os.path.join(output_dir, file_name), "w") as f:
        f.write("\n".join(selected_features.tolist()))
    return selected_features,index

def ridge_feature_selection(X, y, coref_num,dataset_name):
    """ Perform feature selection using Ridge regression.
        This method applies L2 regularization to linear regression, preventing overfitting by penalizing large coefficients.
        args:
            X (pd.DataFrame): the feature matrix
            y (pd.Series): the target variable
            coref_num (int): the number of features to select
        return:
            selected_features (pd.Index): selected feature indices
            index (np.ndarray): indices of selected features
    """
    ridge = Ridge(alpha=0.1,random_state=42)
    ridge.fit(X, y)
    index = abs(ridge.coef_).argsort()[::-1][:coref_num]
    selected_features = X.columns[index]

    output_dir = "./results/coref/"
    os.makedirs(output_dir, exist_ok=True) 

    file_name = f"features_{dataset_name}_ridge_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(os.path.join(output_dir, file_name), "w") as f:
        f.write("\n".join(selected_features.tolist()))
    return selected_features,index

def decision_tree_feature_selection(X, y, coref_num,dataset_name):
    """ Perform feature selection using Decision Tree.
        This method evaluates feature importance using a decision tree classifier.
        args:
            X (pd.DataFrame): the feature matrix
            y (pd.Series): the target variable
            coref_num (int): the number of features to select
        return:
            selected_features (pd.Index): selected feature indices
            index (np.ndarray): indices of selected features
    """
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X, y)
    index = dt.feature_importances_.argsort()[::-1][:coref_num]
    selected_features = X.columns[index]

    output_dir = "./results/coref/"
    os.makedirs(output_dir, exist_ok=True) 

    file_name = f"features_{dataset_name}_DT_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(os.path.join(output_dir, file_name), "w") as f:
        f.write("\n".join(selected_features.tolist()))
    return selected_features,index

def random_forest_feature_selection(X, y, coref_num,dataset_name):
    """ Perform feature selection using Random Forest.
        This method evaluates feature importance using a random forest classifier.
        args:
            X (pd.DataFrame): the feature matrix
            y (pd.Series): the target variable
            coref_num (int): the number of features to select
        return:
            selected_features (pd.Index): selected feature indices
            index (np.ndarray): indices of selected features
    """   
    
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    index = rf.feature_importances_.argsort()[::-1][:coref_num]
    selected_features = X.columns[index]

    output_dir = "./results/coref/"
    os.makedirs(output_dir, exist_ok=True) 

    file_name = f"features_{dataset_name}_RF_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(os.path.join(output_dir, file_name), "w") as f:
        f.write("\n".join(selected_features.tolist()))
    return selected_features,index





from sklearn.feature_selection import mutual_info_classif

def mutual_info_feature_selection(X, y, coref_num, dataset_name):
    """ Perform feature selection using Mutual Information.
        This method selects features with the highest mutual information scores.
    """
    mi_scores = mutual_info_classif(X, y, random_state=42)
    index = np.argsort(mi_scores)[::-1][:coref_num]
    selected_features = X.columns[index]

    output_dir = "./results/coref/"
    os.makedirs(output_dir, exist_ok=True)

    file_name = f"features_{dataset_name}_MutualInfo_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(os.path.join(output_dir, file_name), "w") as f:
        f.write("\n".join(selected_features.tolist()))
    
    return selected_features, index




def get_feature_selection_methods():
    return [

        random_forest_feature_selection
    ]

def process_dataset(dataset_name):
    
    data_path = f"./data/{dataset_name}.csv"
    print(f"Processing dataset: {dataset_name}...") 

    data_df, label_df = load_data_full(data_path)
    feature_selection_algorithms = get_feature_selection_methods()

    if len(data_df.columns) <= 20:
        condition_num = 5
    elif len(data_df.columns) <= 200:
        condition_num = 10
    else:
        condition_num = 20

    for fs_method in feature_selection_algorithms:

        selected_features, index = fs_method(data_df, label_df, condition_num, dataset_name)

    print(f"Finished processing: {dataset_name}\n") 


if __name__ == "__main__":

    datasets = ['PenglungEW']


    
for dataset in datasets:
        process_dataset(dataset)