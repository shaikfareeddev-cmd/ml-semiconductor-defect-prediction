"""Leakage-safe cleaning steps. Everything is learned from training rows only."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


class SECOMCleaner(BaseEstimator, TransformerMixin):
    """Drop uninformative sensors and cap outliers.

    fit() learns, from the training rows only:
      1. which sensors are constant (zero variance),
      2. which sensors are exact duplicates of another sensor,
      3. which sensors are missing in more than `missing_threshold` of wafers,
      4. mean +/- `sigma` * std bounds used to cap extreme readings.
    transform() applies the same column list and bounds to any new data.
    """

    def __init__(self, missing_threshold: float = 0.60, sigma: float = 3.0):
        self.missing_threshold = missing_threshold
        self.sigma = sigma

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.n_input_ = X.shape[1]

        variance = X.var()
        X = X.loc[:, variance.fillna(0) > 0]
        self.n_after_constant_ = X.shape[1]

        X = X.loc[:, ~X.T.duplicated()]
        self.n_after_duplicates_ = X.shape[1]

        X = X.loc[:, X.isna().mean() <= self.missing_threshold]
        self.n_after_missing_ = X.shape[1]

        self.columns_ = X.columns.tolist()
        mean, std = X.mean(), X.std()
        self.lower_ = mean - self.sigma * std
        self.upper_ = mean + self.sigma * std
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).loc[:, self.columns_]
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return list(self.columns_)


def build_preprocessing(n_neighbors: int = 5):
    """Cleaning -> robust scaling -> KNN imputation (scaling first, so KNN
    distances are not dominated by sensors with large units)."""
    return make_pipeline(
        SECOMCleaner(), RobustScaler(), KNNImputer(n_neighbors=n_neighbors)
    )
