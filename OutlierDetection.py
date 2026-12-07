import numpy as np


class OutlierDetection:
    def __init__(self, thrs=0.2, coef=1, outlier_label=0):
        """
        thrs : fraction of the data a point needs as neighbours to be an inlier
        coef : scales the neighbourhood window (coef * std of each column)
        outlier_label : value returned for outliers (inliers are always 1).
                        Use -1 to match the scikit-learn convention.
        """
        self.thrs = thrs
        self.coef = coef
        self.outlier_label = outlier_label
        self.hash_table = {}

    def fit(self, X):
        self.X = np.array(X, dtype=float)
        self.length = len(self.X)
        self.limit = int(self.length * self.thrs)
        self.multipliers = self.coef * self.X.std(axis=0)
        self.predictions = []
        # Reset on every fit so counts from a previous fit never carry over
        self.hash_table = np.zeros(self.length, dtype=int)

        return self

    def _neighbours(self, point):
        """Boolean mask of fitted points inside `point`'s window on every dimension."""
        lower = point - self.multipliers
        upper = point + self.multipliers
        return np.all((lower <= self.X) & (self.X <= upper), axis=1)

    def fit_predict(self, X):
        self.fit(X)
        for i in range(self.length):
            if self.hash_table[i] >= self.limit:
                self.predictions.append(1)
                continue

            mask = self._neighbours(self.X[i])
            self.hash_table += mask
            total = int(mask.sum())

            if total >= self.limit:
                self.predictions.append(1)
            else:
                self.predictions.append(self.outlier_label)

        return self.predictions

    def predict(self, X):
        to_predict = np.array(X, dtype=float)

        if to_predict.shape[1] != self.X.shape[1]:
            raise Exception("Dimension of the data is not same with the fitted data!")

        predictions = []
        for point in to_predict:
            total = int(self._neighbours(point).sum())
            if total >= self.limit:
                predictions.append(1)
            else:
                predictions.append(self.outlier_label)

        return predictions

    def __repr__(self):
        return (
            f"OutlierDetection(threshold = {self.thrs}, coefficient = {self.coef}, "
            f"outlier_label = {self.outlier_label})"
        )
