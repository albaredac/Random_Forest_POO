from math import log
import numpy as np
from abc import ABC, abstractmethod


class Criterion(ABC):
    @abstractmethod
    def calculate_criterion(self, dataset):
        pass

    def calculate_pc(self, dataset, classes):
        dataset_length = len(dataset.y)
        sum = 0
        for sample in dataset.y:
            if(classes == sample):
                sum += 1
        return (sum/dataset_length)


class Gini(Criterion):
    def calculate_criterion(self, dataset):
        if(dataset.all_samples_same_class()):
            gini = 0.00
            return gini
        else:
            type_of_classes = np.unique(dataset.y)
            sum_of_frequencies = 0
            for classes in type_of_classes:
                frequency_of_class = self.calculate_pc(dataset, classes)
                sum_of_frequencies += frequency_of_class**2
            gini = 1 - sum_of_frequencies
            return gini


class Entropy(Criterion):
    def calculate_criterion(self, dataset):
        if(dataset.all_samples_same_class()):
            entropy = 0.00
            return entropy
        else:
            type_of_classes = np.unique(dataset.y)
            sum_of_frequencies = 0
            for classes in  type_of_classes:
                frequency_of_class = self.calculate_pc(dataset, classes)
                sum_of_frequencies += frequency_of_class * log(frequency_of_class, 10)
            entropy = -1 * sum_of_frequencies
            return entropy


class MSE(Criterion):
    @classmethod
    def calculate_pc(self, dataset):
        return np.mean(dataset.y)
    
    def calculate_criterion(self, dataset):
        if(len(dataset.y)==0):
            return 1000000
        else:
            mean=self.calculate_pc(dataset)
            return np.sum((dataset.y - dataset.y.mean()) ** 2)