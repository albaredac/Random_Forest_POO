import numpy as np
class CrossValidation():

    def __init__(self, nsamples, k):
        self.num_samples = nsamples
        self.num_folds = k
        self.folds = None

    def _make_folds(self):
        indexs_list = np.random.permutation(self.num_samples)
        self.folds = np.array_split(indexs_list, self.num_folds)

    def next_fold(self):
        self._make_folds()
        for i in range(len(self.folds)):
            train = []
            validation = []
            for j in range(len(self.folds)):

                if j != i:
                    train.extend(self.folds[j])
                else:
                    validation.extend(self.folds[j])
            train = np.array(train)
            validation = np.array(validation)
            yield train, validation