#!/usr/bin/env python3
# -*- coding:utf-8 -*-
###
# File: /home/richard/projects/helper_gene/utils.py
# Project: /home/richard/projects/helper_gene
# Created Date: Wednesday, May 1st 2024, 5:01:08 pm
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
from typing import List, Tuple
import numpy as np
from scipy.stats import ttest_ind
from scipy.special import softmax
import glob
import os


def load_feature(data_file: str) -> List:
    df = pd.read_csv(data_file, header=None)
    df.columns = ["feature"]
    return df["feature"].tolist()


def load_helper_feature(data_file: str) -> Tuple[List, List]:
    df = pd.read_csv(data_file)
    helper_features = df["helper_features"].tolist()
    core_features = df["core_features"].tolist()

    helper_features = [x for x in helper_features if str(x) != 'nan']
    core_features = [x for x in core_features if str(x) != 'nan']

    return helper_features, core_features


def load_data(data_file: str, label_file: str) -> pd.DataFrame:
    """ Load data and label files and return dataframes
        args:
            data_file (str): the path to the data file
            label_file (str): the path to the label file
        return:
            data_df (pd.DataFrame): the data dataframe
            label_df (pd.DataFrame): the label dataframe
    """

    data_df = pd.read_csv(data_file).set_index("sort")
    # remove name of index
    data_df.index.name = None
    data_df = data_df.transpose()

    # data pd.Series
    label_df = pd.read_csv(label_file, header=None).set_index(0)
    label_df.columns = ["label"]

    # merge data and label
    df = data_df.merge(label_df, left_index=True, right_index=True)

    label_df = df["label"]
    data_df = df.drop(columns=["label"])

    return data_df, label_df


def load_data_full(data_file) -> pd.DataFrame:
    """ Load data file and return dataframe
        args:
            data_file (str): the path to the data file
        return:
            data_df (pd.DataFrame): the data dataframe
    """
    df = pd.read_csv(data_file)
    data_df = df.iloc[:, :-1]
    label_df = df.iloc[:, -1].to_frame()  

    # add sample names
    sample_names = [f"Sample_{i+1}" for i in range(df.shape[0])]

    data_df.index = sample_names
    label_df.index = sample_names
    label_df.columns = ["label"]
    label_df = label_df["label"]

    return data_df, label_df

def find_feature_files(datasets, feature_methods,helper_dir):
    feature_files = []
    for dataset in datasets:
        for method in feature_methods:
            pattern = f"{helper_dir}/features_{dataset}_{method}_*.csv"
            print(pattern)
            feature_files.extend(glob.glob(pattern))
            print(feature_files)
    return feature_files

def process_feature_file(file_path,data_dir):
    file_name = os.path.basename(file_path)
    parts = file_name.rsplit("_") 
    dataset_name, method_name = parts[1], parts[2]
    print(f"Processing {dataset_name} with {method_name} features...")

    data_df, label_df = load_data_full(f"{data_dir}/{dataset_name}.csv")
    feature_list = load_feature(file_path)
    core_features = [data_df.columns.tolist().index(i) for i in feature_list]
    non_core_features = [i for i in range(data_df.shape[1]) if i not in core_features]

    return dataset_name, method_name, data_df, label_df, core_features, non_core_features

def ttest_init(X: pd.DataFrame, y, best_coref_ratio, pop_size) -> np.array:
    """ Initialize the population using t-test
    """
    # fill best_coref_ratio of the random feature with 1
    num_features = X.shape[1]
    num_best_coref = int(best_coref_ratio * num_features)

    population = np.zeros((pop_size, num_features))
    population = pd.DataFrame(population, columns=X.columns)

    # use t-test to find the most significant features for different labels
    df = X.merge(y, left_index=True, right_index=True)
    # calculate t-test
    t_test = []
    for col in X.columns:
        t_test.append(
            ttest_ind(df.loc[df["label"] == 0, col], df.loc[df["label"] == 1,
                                                            col]).pvalue)
    t_test = pd.Series(t_test, index=X.columns)
    t_test = t_test.sort_values()

    # transform p-values to sampling probabilities
    # the smaller the p-value, the higher the probability
    # make sure the sum of probabilities is 1
    # Highlighting the difference between p-values.
    sampling_probs = softmax(-np.log(t_test))

    # for each sample, sample num_best_coref features based on the sampling probability
    for i in range(pop_size):

        selected_features = np.random.choice(t_test.index,
                                             size=num_best_coref,
                                             replace=False,
                                             p=sampling_probs)

        population.loc[i, selected_features] = 1

    return population.values


def random_init(X: pd.DataFrame, best_coref_ratio, pop_size) -> np.array:
    """ random initialize the population
    """
    num_features = X.shape[1]
    population = np.zeros((pop_size, num_features))
    num_best_coref = int(best_coref_ratio * num_features)

    for i in range(pop_size):
        population[i, :num_best_coref] = 1
        np.random.shuffle(population[i])

    assert population.sum() == pop_size * num_best_coref

    return population
