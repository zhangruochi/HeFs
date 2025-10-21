#!/usr/bin/env python3
# -*- coding:utf-8 -*-
###
# File: /home/richard/projects/helper_gene/helper_detector.py
# Project: /home/richard/projects/helper_gene
# Created Date: Wednesday, May 1st 2024, 11:03:25 pm
# Author: Ruochi Zhang
# Email: zrc720@gmail.com
# -----evaluate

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
import os
from utils import load_data, load_feature, load_data_full, find_feature_files, process_feature_file
from pareto2_draft import pareto_select, pareto_replace
# from vis import plot_frontier
from sklearn.model_selection import cross_val_score
import numpy as np
from sklearn.metrics import mutual_info_score
# from sklearn.ensemble import RandomForestClassifier as Classifier
# from sklearn.linear_model import LogisticRegression as Classifier
from sklearn.neighbors import KNeighborsClassifier as Classifier
from sklearn.metrics import accuracy_score
import random
import pandas as pd
from typing import List, Tuple, Dict
# import tensorflow as tf
from torch.utils.tensorboard import SummaryWriter
import time
import csv
from multiprocessing import Pool
from tqdm import tqdm
import math
from copy import deepcopy
# import mlflow

# disable sklearn warnings
import warnings
from sklearn.exceptions import ConvergenceWarning
from sample_clustering import samples_generation
import glob
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def discretize_features(values: np.array, n_bins: int = 100) -> np.array:
    """ Discretize the values into `n_bins` bins.
        args:
            values: the values to discretize
            n_bins(int): the number of bins to use
        return:
            the discretized values
    """
    bins = np.linspace(np.min(values), np.max(values), n_bins)
    return np.digitize(values, bins)


# def calculate_mutual_info(pair):
#     """ Calculate the mutual information between two features.
#         args:
#             pair: a tuple containing the two features
#         return:
#             the mutual information between the two features
#     """
#     core, nf = pair
#     return mutual_info_score(discretize_features(core),
#                              discretize_features(nf))

# def initialize_population(size: int, n: int, ratio: float) -> List:
#     """ Initialize a population of size `size` with `n` features.
#         args:
#             size(int): the size of the population
#             n(int): the number of non_core_features
#             ratio(float): the ratio of non_core_features to be selected
#         return:
#             population(List): the initial population
#     """
#     population = []
#     for _ in range(size):
#         individual = [0] * n
#         for i in range(int(n * ratio)):
#             individual[i] = 1
#         random.shuffle(individual)
#         population.append(individual)

#     return population


def biased_random_ratio(min_ratio: float, max_ratio: float, scale: int = 5) -> float:
    """ Generate a biased random ratio with higher probability for smaller values.
            args:
                min_ratio (float): The minimum ratio.
                max_ratio (float): The maximum ratio.
            return:
                ratio (float): The generated ratio.
        """
    random_value = random.random()  # Generate a random value between 0 and 1
    ratio = min_ratio + (max_ratio - min_ratio) * math.exp(
        -scale * random_value)
    return min(max_ratio, max(min_ratio, ratio))


def initialize_population(size: int, n: int, min_ratio: float,
                          max_ratio: float, scale: int = 5):
    """ Initialize a population of size `size` with `n` features.
        args:
            size(int): the size of the population
            n(int): the number of non_core_features
            min_ratio(float): the minimum ratio of non_core_features to be selected
            max_ratio(float): the maximum ratio of non_core_features to be selected
        return:
            population(List): the initial population
    """

    population = []
    for _ in range(size):
        ratio = biased_random_ratio(min_ratio, max_ratio, scale)
        individual = [0] * n
        for i in range(int(n * ratio)):
            individual[i] = 1
        random.shuffle(individual)
        population.append(individual)

    return population

def random_initialize_population(size: int, n: int) -> List:
    """ Initialize a population of size `size` with `n` features.
        args:
            size(int): the size of the population
            n(int): the number of features
        return:
            population(List): the initial population
    """
    population = []
    for _ in range(size):
        individual = [random.randint(0, 1) for _ in range(n)]
        population.append(individual)
    return population


def evaluate(params) -> Tuple:
    """ Evaluate the individual by training a classifier on the selected features
        and returning the accuracy and complementarity.
        args:
            params: a tuple containing the individual, core_features, non_core_features, X, y, and acc_comp_weight
        return:
            a tuple containing the accuracy and complementarity
    """
    individual, core_features, non_core_features, X, y, acc_comp_weight, mi_matrix = params

    if isinstance(X, List):
        X = np.array(X)

    if isinstance(y, List):
        y = np.array(y)

    features = core_features + [
        non_core_features[i]
        for i in range(len(non_core_features)) if individual[i] == 1
    ]

    if len(features) == len(core_features):
        return [0, 0]
    scores = cross_val_score(Classifier(n_neighbors = 5),
                             X[:, features],
                             y,
                             cv=StratifiedKFold(n_splits=5),
                             scoring="accuracy")

    if len(features) > len(core_features):

        # mutual_infos = [
        #     mutual_info_score(discretize_features(X[:, core]),
        #                       discretize_features(X[:, nf]))
        #     for core in core_features for nf in features
        #     if nf in non_core_features
        # ]
        mutual_info = mi_matrix[np.ix_(core_features, [i for i in range(X.shape[1])])]
        result = mutual_info[:,[nf for nf in features if nf in non_core_features]]
        mutual_infos = result.flatten()


        # average the mutual information scores
        # the larger the mutual information, the samller complementary the feature
        # normalizing the mutual information scores
        if np.max(mutual_infos) == 0:
            complementarity = 1
        else:
            complementarity = 1 - np.mean(mutual_infos) / np.max(mutual_infos)
    else:
        complementarity = 0

    return [np.mean(scores), (complementarity * acc_comp_weight)]


# def mutate(ind: List, prob: float):
#     """ Mutate the individual by flipping each bit with probability `prob`.
#         args:
#             ind(List): the individual to mutate
#             prob(float): the probability of flipping each bit
#     """
#     for i in range(len(ind)):
#         if random.random() < prob:
#             ind[i] = 1 - ind[i]


def mutate(ind: List[int],
           min_mutate_ratio: float = 0.005,
           max_mutate_ratio: float = 0.3):
    """ Mutate the individual by flipping bits to uniformly distribute the number of selected features within a given range.
        Args:
            ind (List[int]): The individual to mutate.
            min_mutate_ratio (float): The minimum ratio of selected features.
            max_mutate_ratio (float): The maximum ratio of selected features.
    """
    total_features = len(ind)
    target_ratio = biased_random_ratio(min_mutate_ratio, max_mutate_ratio)
    current_ratio = sum(ind) / total_features

    if (abs(target_ratio - current_ratio)) < 0.01 or (current_ratio > target_ratio):
        # When close to target ratio, flip one 1 to 0 and one 0 to 1
        ones_indices = [i for i, x in enumerate(ind) if x == 1]
        zeros_indices = [i for i, x in enumerate(ind) if x == 0]
        if ones_indices and zeros_indices:
            ind[random.choice(ones_indices)] = 0
            ind[random.choice(zeros_indices)] = 1
    else:
        for i in range(total_features):
            adjusted_prob = (target_ratio - current_ratio)
            if random.random() < adjusted_prob:
                ind[i] = 1 - ind[i]
                current_ratio = sum(ind) / total_features

def random_mutate(ind: List[int]):
    """ Mutate the individual by flipping bits to uniformly distribute the number of selected features within a given range.
        Args:
            ind (List[int]): The individual to mutate.
    """
    for i in range(len(ind)):
        if random.random() < 0.5:
            ind[i] = 1 - ind[i]

def crossover(parent1: List, parent2: List) -> Tuple:
    """ Perform a single-point crossover between two parents.
        args:
            parent1(List): the first parent
            parent2(List): the second parent
        return:
            a tuple containing the two offspring
    """
    point = random.randint(1, len(parent1) - 2)
    return np.concatenate([parent1[:point], parent2[point:]]), np.concatenate(  # pylint: disable=unsubscriptable-object
        [parent2[:point], parent1[point:]])


def select(population: List, fitness_scores: List, k: int) -> List:
    """ Select the top `k` individuals from the population based on their fitnesses.
        args:
            population(List): the population
            fitness_scores(List): the fitness scores of the population
            k(int): the number of individuals to select
        returns:
            a list containing the top `k` individuals
    """
    selected = sorted(
        zip(population, fitness_scores),
        key=lambda x: sum(x[
            1]),  # we use weighted sum for multi-ojective optimization
        reverse=True)
    return deepcopy([ind for ind, fit in selected[:k]])


def get_k_from_fitness(fitness_scores: List,
                       k: int,
                       top: bool = True) -> Tuple:
    """ Get the top `k` individuals from the population based on their fitnesses.
        args:
            fitness_scores(List): the fitness scores of the population
            k(int): the number of individuals to select
            top(bool): whether to select the top or bottom individuals
        returns:
            a list containing the top `k` individuals
    """

    fitness_scores = np.array(fitness_scores).T

    # sum all the fitness scores for each individual
    fitness_scores = np.sum(fitness_scores, axis=0)
    if top:
        index = np.argsort(fitness_scores)[::-1][:k]
    else:
        index = np.argsort(fitness_scores)[:k]

    scores = fitness_scores[index]
    return index, scores


def replace(population: List, fitness_scores: List, selected_population: List,
            sub_fitness_scores: List, replace_ratio: float) -> List:
    """ Replace the worst individuals in the population with the top individuals from the selected population.
            args:
                population: the population to replace
                fitness_scores: the fitness scores of the population
                selected_population: the selected population
                sub_fitness_scores: the fitness scores of the selected population
                replace_ratio: the ratio of the population to replace
            return:
                population: the replaced population
        """

    if replace_ratio > 0:

        # make sure we replace at least 2 individuals
        replace_num = max(int(len(selected_population) * replace_ratio), 2)

        # select bottom individuals from population
        replace_index, replace_scores = get_k_from_fitness(fitness_scores,
                                                           replace_num,
                                                           top=False)

        # select top individuals from selected_population
        top_index, top_scores = get_k_from_fitness(sub_fitness_scores,
                                                   replace_num,
                                                   top=True)

        replace_num = min(replace_num, len(top_index))

        for i in range(replace_num):
            if top_scores[i] > replace_scores[i]:
                new_ind = deepcopy(selected_population[top_index[i]])
                # TODO: we need a algorithm to make sure the population is diverse and maintain the good fitness
                population[replace_index[i]] = new_ind
                print("Replace {} of score {} with {} of score {}".format(
                    replace_index[i], replace_scores[i], top_index[i],
                    top_scores[i]))

    return population


def helper_selection_ga(df: pd.DataFrame,
                        y: np.ndarray,
                        core_features: List,
                        non_core_features: List,
                        dateset_name,
                        distance_threshold: float,
                        group_ratio: float = 1.0,
                        parent_ratio: int = 0.2,
                        num_generations: int = 100,
                        scale: int = 5,
                        min_mutate_ratio: float = 0.005,
                        max_mutate_ratio: float = 0.3,
                        acc_comp_weight: float = 1,
                        replace_ratio: float = 0.1,
                        mi_matrix: np.ndarray = None,
                        pareto: bool = True,
                        crowded_distance: bool = False,
                        nsga3: bool = True,
                        cpu_ount: int = 32,
                        tensorbaord_log: bool = True,
                        initialize_method: str = "intelligence",
                        mutate_method: str = "intelligence") -> np.array:
    """ Perform genetic algorithm to select helper features.
         his code implements a feature selection method that uses a genetic algorithm to select the best subset of features for a given core set of features.

        1. Initialization: Initialize a population, each bit representing a feature from the non_core_features set 
        2. Genetic Algorithm Main Loop:
            - Evaluate the fitness of each individual in the population
                - fitness 1: the accuracy of the classifier trained on the selected features
                - fitness 2: the complementarity of the selected features based on the mutual information
            - Select the top percent of the population as parents
            - Crossover the parents to generate offspring
            - Mutate the offspring
            - Replace the bottom percent of the population with the offspring
        3. Return the best individual from the population as the selected features
    
        args:
            df (pd.DataFrame): the data
            y (pd.Series): the labels
            distance_threshold (float): the threshold to cluster the samples
            core_features (List): the core features that are always included
            non_core_features (List): the non_core_features that can be selected
            group_ratio (float): the ratio of the initial population relative to the size of the data
            parent_ratio (int): the ratio of the population to select as parents
            num_generations (int): the number of generations to run
            min_mutate_ratio (float): the minimum ratio of selected features
            max_mutate_ratio (float): the maximum ratio of selected features
            acc_comp_weight (float): the weight of the complementarity in the fitness, only used when pareto is False
            replace_ratio (float): the ratio of the selected population to replace, we always replace the bottom percent of the population with the top percent of the selected population
            pareto (bool): whether to use pareto selection
            crowded_distance (bool): whether to use crowded distance for pareto selection
            tensorbaord_log (bool): whether to log to tensorboard
        return:
            best_features (np.array): the best features selected
    """

    if tensorbaord_log:
        writer = SummaryWriter(  # pylint: disable=no-member 
            log_dir=f"./logs/helper/{dataset_name}_{method_name}_" + "initialize_method:" + initialize_method +
            "-" + "mutate_method:" + mutate_method + "-" + time.strftime("%Y%m%d_%H%M%S") + "_" +
            str(os.getpid()))
        
    if df.shape[0] > 1000:
        if dataset_name == "Spambase":
            threshold = 0.1
            df, y = samples_generation(df, y, threshold)
        elif dataset_name == "Semeion":
            threshold = 0.3
            print("generate samples for Semeion")
            df, y = samples_generation(df, y, threshold)
    start_time = time.time()
    X = df.values

    # group_size = int(X.shape[0] * group_ratio)
    group_size = 30

    # for some large dataset, we can use a smaller population size by using a smaller group_ratio
    if initialize_method == "intelligence":
        population = initialize_population(group_size, len(non_core_features),
                                       min_mutate_ratio, max_mutate_ratio, scale)
    elif initialize_method == "random":
        population = random_initialize_population(group_size, len(non_core_features))

    parent_size = int(group_size * parent_ratio)

    with Pool(cpu_ount) as pool:
        for generation in tqdm(range(num_generations), total=num_generations):
            fitness_scores = pool.map(
                evaluate, [(ind, core_features, non_core_features, X.tolist(),
                            y.tolist(), acc_comp_weight, mi_matrix)
                           for ind in population])

            # plot_frontier(fitness_scores, generation)
            # Write average fitness scores to TensorBoard

            if tensorbaord_log:
                writer.add_scalar("Fitness Mean Acc",
                                  np.mean([f[0] for f in fitness_scores]),
                                  global_step=generation)

                writer.add_scalar("Fitness Max Acc",
                                  np.max([f[0] for f in fitness_scores]),
                                  global_step=generation)

                writer.add_scalar("Fitness Complementarity",
                                  np.mean([f[1] for f in fitness_scores]),
                                  global_step=generation)

                # log mean number of features selected
                writer.add_scalar("Total Helper Features",
                                  np.mean([np.sum(ind) for ind in population]),
                                  global_step=generation)

                # log diversity of the population
                writer.add_scalar("Population Diversity",
                                  len(set([tuple(ind) for ind in population])),
                                  global_step=generation)

                writer.add_histogram("Acc Distribution",
                                     np.array([f[0] for f in fitness_scores]),
                                     bins=100,
                                     global_step=generation)

                writer.add_histogram("Complementarity  Distribution",
                                     np.array([f[1] for f in fitness_scores]),
                                     bins=100,
                                     global_step=generation)

                # Visualize top population accourding to the fitness to visualize population as heatmap

                top_population = select(population, fitness_scores,
                                        parent_size // 2)

                top_population = np.array(top_population, dtype=np.float32)
                # Add an extra dimension at the end (axis=-1)
                population_heatmap = np.expand_dims(top_population, axis=-1)

                # Add a batch dimension at the beginning (axis=0)
                population_heatmap = np.expand_dims(population_heatmap, axis=0)

                writer.add_image('Population',
                                 population_heatmap,
                                 global_step=generation,
                                 dataformats='NHWC')

            else:
                print("Generation", generation)
                print("Average accuracy:",
                      np.mean([f[0] for f in fitness_scores]))
                print("Max accuracy:", np.max([f[0] for f in fitness_scores]))
                print("Average complementarity:",
                      np.mean([f[1] for f in fitness_scores]))
                print("Total helper features:",
                      np.mean([np.sum(ind) for ind in population]))
                print("Population diversity:",
                      len(set([tuple(ind) for ind in population])))
                # Save metrics to CSV
                metrics_dict = {
                    'Dataset': dataset_name,  # You'll need to pass this as a parameter
                    'Algorithm': method_name,
                    'Fitness': np.mean([f[0] + f[1] for f in fitness_scores]),
                    'MaxFitness': np.max([f[0] + f[1] for f in fitness_scores]),
                    'FeatureNum': np.mean([np.sum(ind) for ind in population]),
                    'MinFeatureNum': np.min([np.sum(ind) for ind in population]),
                    'MeanAccuracy': np.mean([f[0] for f in fitness_scores]),
                    'MaxAccuracy': np.max([f[0] for f in fitness_scores]),
                    'Complementarity': np.mean([f[1]*np.sum(ind) for f, ind in zip(fitness_scores, population)]),
                    'MaxComplementarity': np.max([f[1]*np.sum(ind) for f, ind in zip(fitness_scores, population)]),
                    # 'run_time': time.time() - start_time,  # You'll need to add start_time at beginning
                    'iter': generation
                }

                # Create or append to CSV file
                csv_file = f"results/helper/{dataset_name}_initialize_method:{initialize_method}-mutate_method:{mutate_method}-min_mutate_ratio:{min_mutate_ratio}-max_mutate_ratio:{max_mutate_ratio}-scale:{scale}-metrics.csv"
                os.makedirs(os.path.dirname(csv_file), exist_ok=True)
                
                file_exists = os.path.isfile(csv_file)
                with open(csv_file, 'a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=metrics_dict.keys())
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(metrics_dict)

            if pareto:
                # select parents based on the fitness scores using pareto selection
                selected_population = pareto_select(population, fitness_scores,
                                                    parent_size,
                                                    crowded_distance, nsga3)
                print("selected_population", len(selected_population))

            else:
                selected_population = select(population, fitness_scores,
                                             parent_size)

            # crossover
            crossover_samples = len(selected_population)
            for i in range(crossover_samples):
                crossover_point = np.random.randint(
                    1, len(selected_population[i]))
                selected_population[i] = selected_population[
                    i][:crossover_point] + selected_population[
                        (i + 1) % len(selected_population)][crossover_point:]

            # mutation
            mutation_samples = len(selected_population)
            for i in range(mutation_samples):
                mutant = selected_population[i]
                if mutate_method == "intelligence":
                    mutate(mutant,
                           min_mutate_ratio=min_mutate_ratio,
                           max_mutate_ratio=max_mutate_ratio)
                elif mutate_method == "random":
                    random_mutate(mutant)

            # select top percent of the selected_population to replace the bottom percent of the population
            sub_fitness_scores = pool.map(
                evaluate, [(ind, core_features, non_core_features, X.tolist(),
                            y.tolist(), acc_comp_weight, mi_matrix)
                           for ind in selected_population])

            print("select population of size {} for replacement".format(
                max(int(len(selected_population) * replace_ratio), 2)))

            if pareto:
                population = pareto_replace(population, fitness_scores,
                                            selected_population,
                                            sub_fitness_scores, replace_ratio)
            else:
                population = replace(population, fitness_scores,
                                     selected_population, sub_fitness_scores,
                                     replace_ratio)

    final_fitnesses = Pool(cpu_ount).map(
        evaluate, [(ind, core_features, non_core_features, X.tolist(),
                    y.tolist(), acc_comp_weight, mi_matrix) for ind in population])

    # log final fitnesses and population to a csv file and tensorboard
    time_stamp = time.strftime("%Y%m%d_%H%M%S")
    spend_time = time.time() - start_time

    with open(f"results/helper/helper_fitness_{dataset_name}_{method_name}_" + "initialize_method:" + initialize_method +
               "-" + "mutate_method:" + mutate_method + "-" + str(min_mutate_ratio) + "-" + str(max_mutate_ratio) + "-" + "scale:" + str(scale) + time_stamp + "spend_time:" + str(spend_time) + ".csv", "w") as f:
        spamwriter = csv.writer(f, delimiter=',')
        help_feature_names = [df.columns[i] for i in non_core_features]
        columns = ["fitness_acc", "fitness_comp"] + help_feature_names
        spamwriter.writerow(columns)
        for i, fitness in enumerate(final_fitnesses):
            spamwriter.writerow([fitness[0], fitness[1]] + population[i])

    best_individual = population[np.argmax([f[0] for f in final_fitnesses])]

    best_features = [
        non_core_features[i] for i in range(len(non_core_features))
        if best_individual[i] == 1
    ]

    # log best fitscore and best subset to tensorboard
    if tensorbaord_log:
        writer.add_scalar("Best Fitness Acc",
                          np.max([f[0] for f in fitness_scores]),
                          global_step=num_generations)
        writer.add_scalar("Best Fitness Complementarity",
                          np.max([f[1] for f in fitness_scores]),
                          global_step=num_generations)
    else:
        print("Best accuracy:", np.max([f[0] for f in fitness_scores]))
        print("Best complementarity:", np.max([f[1] for f in fitness_scores]))
        print("Best features:", best_features)
        

    with open(f"results/helper/features_{dataset_name}_{method_name}_" + "initialize_method:" + initialize_method +
               "-" + "mutate_method:" + mutate_method + "-" + str(min_mutate_ratio) + "-" + str(max_mutate_ratio) + "-" "scale:" + str(scale) + time_stamp + ".csv", "w") as f:

        spamwriter = csv.writer(f, delimiter=',')
        all_helper_features = df.columns[best_features].tolist()
        all_core_features = df.columns[core_features].tolist()

        # pad the helper features or core features if they are not the same length
        if len(all_helper_features) > len(all_core_features):
            all_core_features += [""] * (len(all_helper_features) -
                                         len(all_core_features))
        else:
            all_helper_features += [""] * (len(all_core_features) -
                                           len(all_helper_features))

        spamwriter.writerow(["helper_features", "core_features"])
        for helper_feature, core_feature in zip(all_helper_features,
                                                all_core_features):
            spamwriter.writerow([helper_feature, core_feature])

    return best_features

if __name__ == "__main__":

    # data_df, label_df = load_data("data/HillValley_exact.csv", "data/HillValley_exact-label.csv")

    datasets =  ["PenglungEW"]
 
    feature_methods = ["RF"]   
    helper_dir = "./results/coref"
    # helper_dir = "/home/data/home/ysfan23/uci/fslab/result_features"
    # helper_dir = "/home/data/home/ysfan23/uci/FTGGA/result_features"
    data_dir = "./data"

    feature_files = find_feature_files(datasets, feature_methods,helper_dir)
    if not feature_files:
        print("No matching feature files found.")
    else:
        for file in feature_files: 
            dataset_name, method_name, data_df, label_df, core_features, non_core_features = process_feature_file(file,data_dir)
            mi_matrix = pd.read_csv(f"./results/mi_matrix/{dataset_name}_mi.csv", header=None).values
            y = label_df.values
            avearge_start_time = time.time()
            for i in range(1):
                helper_selection_ga(data_df,
                                    y,
                                    core_features,
                                    non_core_features,
                                    f"{dataset_name}_{method_name}",
                                    distance_threshold=0.1,
                                    group_ratio=1.0,
                                    parent_ratio=0.3,
                                    num_generations=100,
                                    scale=5,    
                                    min_mutate_ratio=0.05,
                                    max_mutate_ratio=0.3,
                                    acc_comp_weight=1,
                                    replace_ratio=0.2,
                                    mi_matrix=mi_matrix,
                                    cpu_ount=32,
                                    pareto=True,
                                    crowded_distance=False,
                                    nsga3=True,
                                    tensorbaord_log=False,
                                    initialize_method="intelligence",
                                    mutate_method="intelligence",
                                    )
                print(f"Finished processing {dataset_name} with {method_name} {i} times.")
            avearge_end_time = time.time()
            average_time = (avearge_end_time - avearge_start_time) / 10
            print(f"Average time for {dataset_name} with {method_name} is {average_time} seconds.")
            with open("results/total_spend_time.csv", "a", newline='') as f:
                writer = csv.writer(f)
                writer.writerow([dataset_name, method_name, f"{average_time:.2f}"])
