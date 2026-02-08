import numpy as np


class Dataset():
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.num_samples, self.num_features = X.shape

    """(NO L'UTILITZEM)
    def mix(self):  
        index_list = np.random.permutation(range(len(self.X)))
        new_X_list = []
        new_X_array = np.array(new_X_list, 'int64')
        new_y_list = []
        new_y_array = np.array(new_y_list, 'int64')
        for i in range(len(index_list)):
            np.append(new_X_array, self.X[index_list[i]])
            np.append(new_y_array, self.y[index_list[i]])
        mixed_Dataset = Dataset(new_X_array, new_y_array)
        return mixed_Dataset
    """

    def select_samples(self, ratio_samples):
        index_list = np.random.choice(range(self.num_samples), size=int(ratio_samples*self.num_samples), replace=True)
        selected_X = self.X[index_list]
        selected_y = self.y[index_list]
        selected_Dataset = Dataset(selected_X, selected_y)
        return selected_Dataset

    def divide(self, feature_position, threshold):
        idx_left = self.X[:, feature_position] < threshold
        idx_right = self.X[:, feature_position] >= threshold
        left_Dataset = Dataset(self.X[idx_left, :], self.y[idx_left])
        right_Dataset = Dataset(self.X[idx_right, :], self.y[idx_right])
        return left_Dataset, right_Dataset

    def majority_class(self):
        labels = list(self.y)
        majority_class = max(set(labels), key=labels.count)

        return majority_class


    def all_samples_same_class(self):
        return (len(np.unique(self.y)) == 1)

