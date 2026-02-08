import numpy as np
from Node import Leaf

from RandomForest import RandomForest


class RandomForestClassifier(RandomForest):

    def _make_leaf(self, dataset):
        label = dataset.majority_class()
        leaf = Leaf(label)
        return leaf

    def predict(self, X):
        ypred = []
        for x in X:
            predictions = [root.predict(x) for root in self._decision_trees]
            ypred.append(max(set(predictions), key = predictions.count))
        return np.array(ypred)
