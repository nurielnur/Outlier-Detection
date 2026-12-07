import os
import time

import numpy as np
import matplotlib.pyplot as plt

from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn import svm

from datasets import make_datasets
from OutlierDetection import OutlierDetection

import warnings
warnings.filterwarnings('ignore')


def main():
    n_samples = 300
    outliers_fraction = 0.2
    n_features = 2 #For generating 2 dimensional Dataset
    random_state = 42 #Same data on every run

    datasets = make_datasets(n_samples, outliers_fraction, n_features, random_state=random_state)
    dataset_names = ["Single blob", "Uneven blobs", "Equal blobs", "Moons"]

    anomaly_algorithms = [
        ("Robust covariance", EllipticEnvelope(contamination=outliers_fraction)),
        ("One-Class SVM", svm.OneClassSVM(nu=outliers_fraction, kernel="rbf",
                                          gamma=0.1)),
        ("Isolation Forest", IsolationForest(contamination=outliers_fraction,
                                             random_state=42)),
        ("Proposed Algorithm", OutlierDetection(thrs = 0.025, coef = 0.30, outlier_label=-1))
    ]

    plt.figure(figsize=(len(anomaly_algorithms) * 2 + 5, 12.5))
    plt.subplots_adjust(left=.05, right=.98, bottom=.001, top=.96, wspace=.05,
                        hspace=.01)
    plot_num = 1

    for i_dataset, X in enumerate(datasets):
        for i_algo, (name, algorithm) in enumerate(anomaly_algorithms):
            plt.subplot(len(datasets), len(anomaly_algorithms), plot_num)
            if i_dataset == 0:
                plt.title(name, size=18)
            if i_algo == 0:
                plt.ylabel(dataset_names[i_dataset], size=14)

            t0 = time.time()
            y_pred = np.asarray(algorithm.fit_predict(X))
            elapsed = time.time() - t0

            plt.scatter(X[:, 0], X[:, 1], s=10, c=y_pred, vmin=-1, vmax=1)
            plt.xticks(())
            plt.yticks(())
            plt.text(.99, .01, f"{elapsed:.2f}s".lstrip("0"),
                     transform=plt.gca().transAxes, size=13,
                     horizontalalignment="right")
            plot_num += 1

    os.makedirs("docs", exist_ok=True)
    plt.savefig(os.path.join("docs", "comparison.png"), dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
