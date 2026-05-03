import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from fontTools.misc.classifyTools import Classifier

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ucimlrepo import fetch_ucirepo


class Main:
    def main():
        # Load data from repository
        wine = fetch_ucirepo(id=109)
        X = wine.data.features
        y = wine.data.targets

        #Plot classes
        fig, axs = plt.subplots(2, 3, figsize=(13, 8))
        colors = {1:'tab:red', 2:'tab:blue', 3:'tab:green'}
        axs[0,0].scatter(x=X['Color_intensity'], y=X['Proline'], c=y['class'].map(colors), alpha=0.5, s=3)

        y = wine.data.targets.to_numpy().ravel()

        # Split data to train and test part
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # Support Vector Classifier (SVC)
        for c in [0.0001, 0.001, 0.003, 0.005, 0.008, 0.01, 0.1, 1]:
            svm = make_pipeline(
                StandardScaler(),
                SVC(kernel='linear', C=c, gamma='auto')
            )
            svm.fit(X_train, y_train)
            train_acc = svm.score(X_train, y_train)
            test_acc = svm.score(X_test, y_test)
            y_pred = svm.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            axs[0,1].scatter(c, train_acc, color='blue', marker='o', label="Training Accuracy")
            axs[0,1].scatter(c, test_acc, color='red', marker='x', label="Test Accuracy")
            axs[0,1].scatter(c, accuracy, color='green', marker='^', label="Accuracy")
        axs[0,1].set_title('Support Vector Classifier')
        axs[0, 1].semilogx()

        svc_C = 0.005
        svm = make_pipeline(
            StandardScaler(),
            SVC(kernel='linear', C=c, gamma='auto')
        )
        svm.fit(X_train, y_train)
        y_pred = svm.predict(X_test)
        svc_accuracy = accuracy_score(y_test, y_pred)

        # Logistic Regression Classifier
        for c in [0.0001, 0.001, 0.003, 0.005, 0.008, 0.01, 0.1, 0.3, 0.5, 0.8, 1, 10]:
            logreg = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c)
            )
            logreg.fit(X_train, y_train)
            train_acc = logreg.score(X_train, y_train)
            test_acc = logreg.score(X_test, y_test)
            y_pred = logreg.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            axs[0,2].scatter(c, train_acc, color='blue', marker='o', label="Training Accuracy")
            axs[0,2].scatter(c, test_acc, color='red', marker='x', label="Test Accuracy")
            axs[0,2].scatter(c, accuracy, color='green', marker='^', label="Accuracy")
        axs[0,2].set_title('Logistic Regression Classifier')
        axs[0, 2].semilogx()

        log_reg_C = 0.008
        logreg = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=log_reg_C)
        )
        logreg.fit(X_train, y_train)
        y_pred = logreg.predict(X_test)
        log_reg_accuracy = accuracy_score(y_test, y_pred)

        # Stochastic Grade (SGD)
        for loss in ['hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron', 'squared_error', 'huber',
                     'epsilon_insensitive', 'squared_epsilon_insensitive']:
            sgd = make_pipeline(
                StandardScaler(),
                SGDClassifier(loss=loss)
            )
            sgd.fit(X_train, y_train)
            train_acc = sgd.score(X_train, y_train)
            test_acc = sgd.score(X_test, y_test)
            y_pred = sgd.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            axs[1,0].scatter(loss, train_acc, color='blue', marker='o', label="Training Accuracy")
            axs[1,0].scatter(loss, test_acc, color='red', marker='x', label="Test Accuracy")
            axs[1,0].scatter(loss, accuracy, color='green', marker='^', label="Accuracy")
        axs[1,0].tick_params(axis='x', labelrotation=90)
        axs[1,0].set_title('Stochastic Grade Classifier')

        loss = 'perceptron'
        sgd = make_pipeline(
            StandardScaler(),
            SGDClassifier(loss=loss)
        )
        sgd.fit(X_train, y_train)
        train_acc = sgd.score(X_train, y_train)
        test_acc = sgd.score(X_test, y_test)
        y_pred = sgd.predict(X_test)
        sgd_accuracy = accuracy_score(y_test, y_pred)

        # Decison Tree Classifier
        for max_depth in [2, 3, 4, 5, 6, 7, 8, 11, 15]:
            dt = make_pipeline(
                StandardScaler(),
                DecisionTreeClassifier(max_depth=max_depth)
            )
            dt.fit(X_train, y_train)
            train_acc = dt.score(X_train, y_train)
            test_acc = dt.score(X_test, y_test)
            y_pred = dt.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            axs[1,1].scatter(max_depth, train_acc, color='blue', marker='o', label="Training Accuracy")
            axs[1,1].scatter(max_depth, test_acc, color='red', marker='x', label="Test Accuracy")
            axs[1,1].scatter(max_depth, accuracy, color='green', marker='^', label="Accuracy")
            if max_depth == 2:
                axs[1, 1].legend(loc='lower right')
        axs[1,1].set_title('Decision Tree Classifier')


        dt_max_depth = 4
        dt = make_pipeline(
            StandardScaler(),
            DecisionTreeClassifier(max_depth=dt_max_depth)
        )
        dt.fit(X_train, y_train)
        train_acc = dt.score(X_train, y_train)
        test_acc = dt.score(X_test, y_test)
        y_pred = dt.predict(X_test)
        dt_accuracy = accuracy_score(y_test, y_pred)

        # K-Nearest Neighbors
        for n_neighbors in [5, 10, 15, 18, 19, 20, 21, 22, 25, 30]:
            knn = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=n_neighbors)
            )
            knn.fit(X_train, y_train)
            train_acc = knn.score(X_train, y_train)
            test_acc = knn.score(X_test, y_test)
            y_pred = knn.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            axs[1,2].scatter(n_neighbors, train_acc, color='blue', marker='o', label="Training Accuracy")
            axs[1,2].scatter(n_neighbors, test_acc, color='red', marker='x', label="Test Accuracy")
            axs[1,2].scatter(n_neighbors, accuracy, color='green', marker='^', label="Accuracy")
        axs[1,2].set_title('K-Nearest Neighbor Classifier')

        number_of_neighbors = 25
        knn = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=number_of_neighbors))
        knn.fit(X_train, y_train)
        train_accuracy = knn.score(X_train, y_train)
        test_accuracy = knn.score(X_test, y_test)
        y_pred = knn.predict(X_test)
        knn_accuracy = accuracy_score(y_test, y_pred)

        # print results
        print(f"Support Vector Classifier (SVC)     | C={svc_C} - accuracy: {100 * svc_accuracy:.2f}%")
        print(f"Logistic Regression Classifier      | C={log_reg_C} - accuracy: {100 * log_reg_accuracy:.2f}%")
        print(f"Stochastic Grade Classifier (SGD)   | loss={loss} - accuracy: {100 * sgd_accuracy:.2f}%")
        print(f"Decision Tree Classifier            | max depth={dt_max_depth} - accuracy: {100 * dt_accuracy:.2f}%")
        print(f"K Nearest Neighbors                 | neighbors={number_of_neighbors} - accuracy: {100 * knn_accuracy:.2f}%")
        plt.show()


if __name__ == '__main__':
    Main.main()
