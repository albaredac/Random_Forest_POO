import numpy as np
from Node import Parent
from DataSet import Dataset
from abc import ABC, abstractmethod
from TreeVisitor import PrintVisitor, FeatureImportanceVisitor
from random import randint
import logging

class RandomForest(ABC):
    def __init__(self, num_trees, max_depth, min_size_split, ratio_samples, ratio_features, criterion, makeTrees):
        self.num_trees = num_trees
        self.max_depth = max_depth
        self.min_size_split = min_size_split
        self.ratio_samples = ratio_samples
        self.ratio_features = ratio_features
        self.criterion = criterion
        self._decision_trees = []
        self.makeTrees = makeTrees


    def fit(self, X, y):
        dataset = Dataset(X,y)
        self._decision_trees = self.makeTrees.make_decisions_trees(dataset,self)


    def _make_parent(self, dataset, depth):
        min_impurity = 1000000000000
        best_feature_index = 0
        best_threshold = 0

        idx_value = randint(0,dataset.num_samples-1)

        idx_features = np.random.choice(range(dataset.num_features) , size=int(dataset.num_features*self.ratio_features), replace=False)
        for feature_position in idx_features:
            """ Ara, per a tots els valors, nomes volem un objecte
            for value in np.unique(dataset.X[:,feature_position]):
            """
            value = dataset.X[idx_value, feature_position]
            left_dataset, right_dataset = dataset.divide(feature_position, value)
            impurity = self._calculate_impurity(left_dataset, right_dataset)
            if(impurity < min_impurity):
                min_impurity = impurity
                best_feature_index = feature_position
                best_threshold = value

        left_dataset, right_dataset = dataset.divide(best_feature_index, best_threshold)


        assert left_dataset.num_samples > 0 or right_dataset.num_samples > 0
        if left_dataset.num_samples == 0 or right_dataset.num_samples == 0:
            logging.debug('Creem fulla')
            return self._make_leaf(dataset)

        else:
            parent = Parent(best_feature_index, best_threshold, depth)
            logging.debug('Creem un pare')
            parent.left_child = self._make_node(left_dataset, depth+1)
            logging.debug('Creem un pare')
            parent.right_child = self._make_node(right_dataset, depth+1)
            return parent


    def _make_node(self, dataset, depth):
        if depth < self.max_depth and dataset.num_samples > self.min_size_split and len(np.unique(dataset.y)) > 1:
            logging.debug(('Creem un pare'))
            node = self._make_parent(dataset, depth)
        else:
            logging.debug('Creem una fulla')
            node = self._make_leaf(dataset)
        return node

    @abstractmethod
    def _make_leaf(self, dataset):
        pass

    @abstractmethod
    def predict(self, X):
        pass


    def _calculate_impurity(self, left_dataset, right_dataset):
        dataset_length = len(left_dataset.y) + len(right_dataset.y)
        left_impurity = self.criterion.calculate_criterion(left_dataset)
        right_impurity = self.criterion.calculate_criterion(right_dataset)
        impurity_ratio = (len(left_dataset.y)/dataset_length) * left_impurity + (len(right_dataset.y)/dataset_length) * right_impurity
        return impurity_ratio

    def print_trees(self):
        initial_depth = 1
        visitor = PrintVisitor(initial_depth)
        iteration=1
        for tree in self._decision_trees:
            print("")
            print("decision tree " + str(iteration))
            tree.accept_visitor(visitor)
            iteration+=1


    def feature_importance(self, num_features):
        occurences = np.zeros(num_features)
        visitor = FeatureImportanceVisitor(occurences)
        for tree in self._decision_trees:
            tree.accept_visitor(visitor)
        return visitor.occurences
