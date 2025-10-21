#!/usr/bin/env python3
# -*- coding:utf-8 -*-
###
# File: /home/richard/projects/helper_gene/sample_clustering.py
# Project: /home/richard/projects/helper_gene
# Created Date: Sunday, July 14th 2024, 5:05:19 pm
# Author: Ruochi Zhang
# Email: zrc720@gmail.com
# -----
# Last Modified: Sun Jul 14 2024
# Modified By: Ruochi Zhang
# -----
# Copyright (c) 2024 Bodkin World Domination Enterprises
#
# MIT License
#
# Copyright (c) 2024 Ruochi Zhang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# -----
###

import pandas as pd
import numpy as np
# normalize data
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from collections import defaultdict
import random


def samples_generation(data_df: pd.DataFrame,
                       y: np.ndarray,
                       distance_threshold: float = 0.1,
                       min_samples: int = 256):

    if data_df.shape[0] <= min_samples:
        return data_df

    # shuffle
    data_df["y"] = y
    data_df = data_df.sample(frac=1, random_state=42).reset_index(drop=True)
    y = data_df["y"]
    data_df = data_df.drop(columns=["y"])

    scaler = StandardScaler()
    data = scaler.fit_transform(data_df)
    data_df = pd.DataFrame(data, columns=data_df.columns)

    # clusutering data based on similarity. set 90% similarity as threshold
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric='cosine',
        linkage='average',
        distance_threshold=distance_threshold).fit(data_df)

    # get cluster labels

    cluster_labels = clustering.labels_
    cluster_dict = defaultdict(list)
    for i, cluster in enumerate(cluster_labels):
        cluster_dict[cluster].append(i)

    # remove duplicated samples in the same cluster
    new_data = []
    for k, v in cluster_dict.items():
        if len(v) > 1:
            new_data.append(random.choice(v))

    df = data_df.iloc[new_data].reset_index(drop=True)
    y = np.array([y[_] for _ in new_data])

    return df, y


def pairwise_similarity(data_df: pd.DataFrame):

    def cosine_similarity(x, y):
        return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

    similarity_matrix = np.zeros((data_df.shape[0], data_df.shape[0]))
    for i in range(data_df.shape[0]):
        for j in range(data_df.shape[0]):
            similarity_matrix[i,
                              j] = cosine_similarity(data_df.iloc[i],
                                                     data_df.iloc[j])

    # # binarize the similarity matrix with 0.9 as threshold
    # similarity_matrix = np.where(similarity_matrix >= 0.9, 1, 0)

    return similarity_matrix


def draw_pairwise_similarity(data_df: pd.DataFrame):
    import seaborn as sns
    import matplotlib.pyplot as plt

    distance = pairwise_similarity(data_df)
    sns.heatmap(distance, cmap='viridis')
    plt.savefig("pairwise_similarity.png")


if __name__ == '__main__':
    from utils import load_data, load_feature
    data_df, label_df = load_data("data/clean2.csv", "data/clean2-label.csv")
    small_data_df, y = samples_generation(data_df, label_df.values)

    print(small_data_df)
    print(small_data_df.shape)
    print(y)
    draw_pairwise_similarity(small_data_df)
