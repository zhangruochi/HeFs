#!/usr/bin/env python3
# -*- coding:utf-8 -*-
###
# File: /home/richard/projects/helper_gene/pareto.py
# Project: /home/richard/projects/helper_gene
# Created Date: Monday, May 6th 2024, 10:26:58 pm
# Author: Ruochi Zhang
# Email: zrc720@gmail.com
# -----
# Last Modified: Fri Jul 12 2024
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
from copy import deepcopy
from typing import List, Tuple, Dict
import numpy as np
from typing import List, Dict


def calculate_divisions_slower(n):
    return max(1, int(np.log(n + 1) * np.cbrt(n)))


def dominates(ind1: List, ind2: List) -> bool:
    """Determine if individual 1 dominates individual 2, assuming all objectives are to be maximized.
       ind1 dominates ind2 means:
       - ind1 is not worse than ind2 in any objective
       - ind1 is strictly better than ind2 in at least one objective
       args:
            ind1: list of objective values for individual 1
            ind2: list of objective values for individual 2
        return:
            True if ind1 dominates ind2, False otherwise
    """

    better_in_any = False
    for i in range(len(ind1)):
        if ind1[i] > ind2[i]:
            better_in_any = True
        if ind1[i] < ind2[i]:
            return False
    return better_in_any


def crowding_distance(front: List, fitnesses: List) -> Dict:
    """Calculate crowding distance for each individual in a front. Crowding distance is the sum of the normalized distances between the previous and next individual for each objective.
        args:
            front: list of individuals
            fitnesses: list of fitness values for each individual
        return:
            distances: list of crowding distances for each individual
    """
    n = len(front)
    if n == 0:
        return []

    distances = {i: 0 for i in front}
    number_of_objectives = len(fitnesses[0])

    for i in range(number_of_objectives):
        # Sort individuals based on the objective `i`
        sorted_front = sorted(front, key=lambda x: fitnesses[x][i])
        # Boundary individuals always have infinite crowding distance
        distances[sorted_front[0]] = float('inf')
        distances[sorted_front[-1]] = float('inf')

        # Maximum and minimum objective values
        max_value = fitnesses[sorted_front[-1]][i]
        min_value = fitnesses[sorted_front[0]][i]

        # Normalize the objective values if not constant
        if max_value > min_value:
            norm = max_value - min_value
            # Calculate the crowding distance for the rest of the individuals
            for j in range(1, n - 1):
                # Add the normalized distance between the previous and next individual
                distances[sorted_front[j]] += (
                    fitnesses[sorted_front[j + 1]][i] -
                    fitnesses[sorted_front[j - 1]][i]) / norm

    # print(distances)
    # for k in distances:
    #     print(k, distances[k])
    #     print(fitnesses[k])

    return distances


def  pareto_k_from_fitness(fitness_scores: List,
                          population: List,
                          k: int,
                          top=True,
                          crowded_distance=False,
                          nsga3=True) -> Tuple:
    """ Select the top `k` individuals from the population based on Pareto dominance.
        args:
            fitness_scores: list of fitness values for each individual
            k: number of individuals to select
            top: whether to select the top k individuals
        return:
            top_index: index of selected individuals
            top_scores: scores of selected individuals
    """
    # sort the individuals based on the front level and crowding distance
    fronts = detect_pareto(population, fitness_scores)
    # sort each front based on crowding distance

    sorted_fronts = []
    for front in fronts:

        if crowded_distance:
            distances = crowding_distance(front, fitness_scores)
            sorted_front = sorted(front,
                                  key=lambda x: distances[x],
                                  reverse=True)
        if nsga3:
            n_objs = len(fitness_scores[0])
            n_divisions = calculate_divisions_slower(len(front))
            ref_points = generate_reference_points(n_objs, n_divisions)
            sorted_front = nsga3_sort(front, fitness_scores, ref_points)

        sorted_fronts.extend(sorted_front)

    top_index = []
    top_scores = []

    if not top:
        sorted_fronts = sorted_fronts[::-1]

    for ind in sorted_fronts:
        if len(top_index) < k:
            top_index.append(ind)
            top_scores.append(fitness_scores[ind])
    return top_index, top_scores


def pareto_replace(population: List, fitness_scores: List,
                   selected_population: List, sub_fitness_scores: List,
                   replace_ratio: float) -> List:
    """ Replace the worst individuals in the population with the best individuals from the selected population based on Pareto dominance.
        args:
            population: list of individuals
            fitness_scores: list of fitness values for each individual
            selected_population: list of selected individuals
            sub_fitness_scores: list of fitness values for each selected individual
            replace_ratio: ratio of individuals to replace
    """

    if replace_ratio > 0:
        # make sure we replace at least 5 individuals
        replace_num = max(int(len(selected_population) * replace_ratio), 3)

        # select bottom individuals from population
        replace_index, replace_scores = pareto_k_from_fitness(
            fitness_scores,
            population,
            replace_num,
            top=False,
            crowded_distance=False,
            nsga3=True)

        # select top individuals from selected_population
        top_index, top_scores = pareto_k_from_fitness(sub_fitness_scores,
                                                      selected_population,
                                                      replace_num,
                                                      top=True,
                                                      crowded_distance=False,
                                                      nsga3=True)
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


def detect_pareto(population: List, fitnesses: List) -> List:

    # Step 1: Calculate the Pareto fronts
    fronts = []
    # S is the set of solutions that are dominated by a solution
    dominated_individuals = [[] for _ in range(len(population))]
    # n is the number of solutions that dominate a solution
    domination_count = [0] * len(population)
    # rank is the rank of the solution
    rank = [0] * len(population)

    for p in range(len(population)):
        for q in range(len(population)):
            # Check if p dominates q or q dominates p
            if q != p:
                dom_p = dominates(fitnesses[p], fitnesses[q])
                dom_q = dominates(fitnesses[q], fitnesses[p])

                if dom_p:
                    # p dominates q
                    dominated_individuals[p].append(q)
                elif dom_q:
                    # how many solutions dominate p
                    domination_count[p] += 1

        # no solution dominates p
        if domination_count[p] == 0:
            # p belongs to the first front
            rank[p] = 0
            if len(fronts) == 0:
                fronts.append([])
            fronts[0].append(p)

    # for _ in fronts[0]:
    #     print('fronts[0]:', _)
    #     print('domination_ind:', dominated_individuals[_])
    #     print('domination_count:', domination_count[_])

    # Step 2: Calculate the rest of the fronts
    level = 0
    while level <= len(fronts) - 1 and len(fronts[level]) > 0:
        next_front = []
        for p in fronts[level]:
            # for each solution q dominated by p
            for q in dominated_individuals[p]:
                # decrease the domination count of q by 1 and if it becomes 0, add q to the next front
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    rank[q] = level + 1
                    next_front.append(q)

        if len(next_front) > 0:
            fronts.append(next_front)

        level += 1

    return fronts


def generate_reference_points(n_objs: int, n_divisions: int) -> np.ndarray:
    """Generate a set of reference points for NSGA-III.
    args:
        n_objs: number of objectives
        n_divisions: number of divisions for reference points
    return:
        ref_points: array of reference points
    """

    def generate_recursive(n_objs, n_divisions, prefix):
        if n_objs == 1:
            return [prefix + [n_divisions]]
        points = []
        for i in range(n_divisions + 1):
            points += generate_recursive(n_objs - 1, n_divisions - i,
                                         prefix + [i])
        return points

    points = generate_recursive(n_objs, n_divisions, [])
    ref_points = np.array(points) / n_divisions
    return ref_points


def normalize_fitness(fitnesses: np.ndarray) -> np.ndarray:
    """Normalize fitness values.
    args:
        fitnesses: array of fitness values
    return:
        norm_fitnesses: array of normalized fitness values
    """
    min_values = np.min(fitnesses, axis=0)
    max_values = np.max(fitnesses, axis=0)
    # epsilon = 1e-10  # 一个很小的数
    # norm_fitnesses = (fitnesses - min_values) / (max_values - min_values + epsilon)
    norm_fitnesses = (fitnesses - min_values) / (max_values - min_values)
    return norm_fitnesses


def associate_to_reference_points(fitnesses: np.ndarray,
                                  ref_points: np.ndarray) -> List[int]:
    """Associate each fitness to a reference point.
    args:
        fitnesses: array of fitness values
        ref_points: array of reference points
    return:
        associations: list of reference point indices for each fitness
    """
    distances = np.linalg.norm(fitnesses[:, None] - ref_points, axis=2)
    associations = np.argmin(distances, axis=1)
    return associations


def nsga3_sort(front: List[int], fitnesses: List[List[float]],
               ref_points: np.ndarray) -> List[int]:
    """Sort a front using NSGA-III reference point method.
    args:
        front: list of individuals
        fitnesses: list of fitness values for each individual
        ref_points: array of reference points
    return:
        sorted_front: list of sorted individuals
    """
    norm_fitnesses = normalize_fitness(np.array([fitnesses[i] for i in front]))
    associations = associate_to_reference_points(norm_fitnesses, ref_points)
    unique, counts = np.unique(associations, return_counts=True)
    ref_point_counts = dict(zip(unique, counts))
    sorted_front = []
    for ref_point, count in sorted(ref_point_counts.items(),
                                   key=lambda item: item[1]):
        indices = np.where(associations == ref_point)[0]
        sorted_front.extend([front[i] for i in indices])

    return sorted_front


def pareto_select(population: List,
                  fitnesses: List,
                  k: int,
                  crowded_distance=False,
                  nsga3=True) -> List:
    """ Select the top `k` individuals from the population based on Pareto dominance.
        args:
            population: list of individuals
            fitnesses: list of fitness values for each individual
            k: number of individuals to select
            crowded_distance: whether to use crowding distance for selection
        return:
            selected: list of selected individuals
    """
    fronts = detect_pareto(population, fitnesses)

    # Step 3: Include individuals from top fronts until the number of selected individuals is filled
    selected = []
    front_level = 0
    while len(selected) < k and front_level < len(fronts):
        front = fronts[front_level]
        if crowded_distance:
            distances = crowding_distance(front, fitnesses) 
            # Sort the front based on crowding distance
            front = sorted(front, key=lambda x: distances[x], reverse=True)

        if nsga3:
            n_objs = len(fitnesses[0])
            n_divisions = max(1, len(front) // 3)
            ref_points = generate_reference_points(n_objs, n_divisions)
            front = nsga3_sort(front, fitnesses, ref_points)

        for ind in front:
            if len(selected) < k:
                selected.append(population[ind])
            else:
                break

        front_level += 1

    return deepcopy(selected)


# # Example usage
# n_objs = 3  # Number of objectives
# n_divisions = 12  # Number of divisions for reference points

# front = [0, 1, 2, 3, 4, 5]
# fitnesses = [
#     [0.1, 0.4, 0.5],
#     [0.3, 0.2, 0.5],
#     [0.4, 0.4, 0.2],
#     [0.7, 0.1, 0.2],
#     [0.5, 0.5, 0.1],
#     [0.6, 0.3, 0.1]
# ]

# ref_points = generate_reference_points(n_objs, n_divisions)
# sorted_front = nsga3_sort(front, fitnesses, ref_points)

# print("Sorted front:", sorted_front)
