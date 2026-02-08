import numpy as np
from Criterion import Gini, Entropy, MSE
from DataSet import Dataset
from CrossValidation import CrossValidation
from RandomForestClassifier import RandomForestClassifier
from RandomForestRegressor import RandomForestRegressor
from math import sqrt
import matplotlib.pyplot as plt
from makeTrees import Lineal, Multiprocessing
import logging
import multiprocessing

from mnist import load
#from keras.datasets import mnist

from sklearn.datasets import load_iris
from sklearn.datasets import load_boston



if __name__ == "__main__":

    logging.info("Pernseu a actualitzar els valors a la zona de selecció de paràmetres")

    # NO PODEM POSAR CLASSIFIER FALSE I MNIST TRUE!!!
    Classifier = False
    MNIST = False  # si es False tindrem Iris
    sin = True      # si es False tindre load_boston

    if Classifier:
        if not MNIST:
            iris = load_iris()
            print(iris.DESCR)
            X,y = iris.data, iris.target
        else:
            X_train,y_train,X_test,y_test = load()

    else:
        def sin():
            rng = np.random.RandomState(1)
            X = np.sort(5 * rng.rand(200, 1), axis=0)
            y = np.sin(X).ravel()
            return X, y

        if sin:
            X, y = sin()

        else:
            X, y = load_boston(return_X_y=True)

        logging.debug('X: {}'.format(X))
        logging.debug('y: {}'.format(y))


    if (Classifier):
        # Gini() o Entropy()
        criterion = Gini()
    else:
        # MSE()
        criterion = MSE()

    # Lineal() o Multiprocessing()
    makeTrees = Lineal()

    # HIPERPARÀMETES! (per defecte 80, 10, 5, 0.7 i 5)
    num_trees = 80
    max_depth = 20
    min_size_split = 20
    ratio_samples = 0.75
    num_of_iterations = 5

    """
    if(multiprocessing.cpu_count()==8):
        print("8 cores")
    else:
        print(multiprocessing.cpu_count())
    """

    ratio_train, ratio_test, ratio_val = 0.7, 0.2, 0.1

    if(MNIST):
        num_samples = len(X_train) + len(X_test)
        num_features = len(X_train[0]) + len(X_train[0])

    else:
        num_samples, num_features = X.shape

    ratio_features = sqrt(num_features)/num_features

    llista_resultats = []

    if(not MNIST or not Classifier):
        cross_validation = CrossValidation(num_samples, num_of_iterations)
        for idx_train, idx_test in cross_validation.next_fold():
            X_train, y_train = X[idx_train], y[idx_train]
            X_test, y_test = X[idx_test], y[idx_test]

            print("")
            print("")
            print("")

            if(Classifier):
                rf = RandomForestClassifier(num_trees, max_depth, min_size_split, ratio_samples, ratio_features, criterion, makeTrees)
            else:
                rf = RandomForestRegressor(num_trees, max_depth, min_size_split, ratio_samples, ratio_features, criterion, makeTrees)

            rf.fit(X_train, y_train)
            ypred = rf.predict(X_test)
            num_samples_test = len(y_test)

            if(Classifier):
                num_correct_predictions = np.sum(ypred == y_test)
                accuracy = num_correct_predictions / float(num_samples_test)
                llista_resultats.append(100*np.round(accuracy, decimals=2))

            else:
                sum_of_prediction = 0
                distance = 0

                rmse_fold = np.sqrt(np.sum((ypred - y_test) ** 2) / float(len(y_test)))

                llista_resultats.append(rmse_fold)


    else:
        print("")

        if (Classifier):
            rf = RandomForestClassifier(num_trees, max_depth, min_size_split, ratio_samples, ratio_features, criterion,
                                        makeTrees)
        else:
            rf = RandomForestRegressor(num_trees, max_depth, min_size_split, ratio_samples, ratio_features, criterion,
                                       makeTrees)

        rf.fit(X_train, y_train)
        ypred = rf.predict(X_test)
        num_samples_test = len(y_test)

        if (Classifier):
            num_correct_predictions = np.sum(ypred == y_test)
            accuracy = num_correct_predictions / float(num_samples_test)
            llista_resultats.append(100 * np.round(accuracy, decimals=2))

        else:
            sum_of_prediction = 0
            distance = 0

            rmse_fold = np.sqrt(np.sum((ypred - y_test) ** 2) / float(len(y_test)))

            llista_resultats.append(rmse_fold)

    print("")
    print("PRINT TREES: ")
    rf.print_trees()

    print("")
    print("FEATURE IMPORTANCE: ")
    occurences = rf.feature_importance(num_features)
    for i in range(len(occurences)):
        if(occurences[i]!=0):
            print("\t feature " + str(i) + " appears " + str(int(occurences[i])) + " times")


    llista_resultats = np.array(llista_resultats)
    mitjana = np.mean(llista_resultats)
    if(Classifier):
        print("")
        print('Accuracy {} %'.format(mitjana))
        print("")
    else:
        print("")
        print("Desviació mitjana: {}".format(mitjana))
        print("")