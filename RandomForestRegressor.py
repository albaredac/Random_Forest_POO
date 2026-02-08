import numpy as np
from Node import Parent, Leaf
from RandomForest import RandomForest


class RandomForestRegressor(RandomForest):

    def _make_leaf(self, dataset):
        leaf = Leaf(np.mean(dataset.y))
        return leaf

    def predict(self, X):
        ypred = []
        for x in X:
            predictions = [root.predict(x) for root in self._decision_trees]
            mitjana = np.mean(predictions)
            ypred.append(mitjana)
        return np.array(ypred)
