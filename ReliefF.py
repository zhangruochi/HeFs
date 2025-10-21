import os
from utils import load_data_full
# from skfeature.function.statistical_based import reliefF
from skfeature.function.similarity_based import reliefF
import numpy as np
import pandas as pd


datasets = ["PenglungEW"]

# Function to apply ReliefF and save the selected features
def apply_reliefF_and_save(dataset_name):
    # Step 1: Load data
    data_df, label_df = load_data_full(f"./data/ReliefF-data/{dataset_name}.csv")

    # Step 2: Apply ReliefF to select the top 5% features
    X = data_df.values
    y = label_df.values.ravel()  # 转换为一维数组，避免潜在错误

    # Apply ReliefF for feature selection
    reliefF_result = reliefF.reliefF(X, y)
    print(len(reliefF_result))

    # Get the top 5% of features
    top_5_percent = max(1, int(len(reliefF_result) * 0.05))  # 至少保留1个特征，防止top_5_percent=0
    selected_features = np.argsort(reliefF_result)[-top_5_percent:]
    print(len(selected_features))

    # Step 3: Filter the dataset based on selected features
    selected_data = data_df.iloc[:, selected_features]

    # **添加label列**
    selected_data["label"] = label_df.values  

    # Step 4: Save the filtered data
    output_folder = "./data/ReliefF-data2"
    os.makedirs(output_folder, exist_ok=True)

    output_path = os.path.join(output_folder, f"{dataset_name}.csv")
    selected_data.to_csv(output_path, index=False)  # 确保不保存索引
    print(f"Processed and saved: {dataset_name}")

# Process all datasets in the list
for dataset in datasets:
    apply_reliefF_and_save(dataset)
