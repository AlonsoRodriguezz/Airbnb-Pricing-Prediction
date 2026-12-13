from abc import ABC, abstractmethod
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

class BasePreprocess(ABC, BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    @abstractmethod
    def transform(self, X):
        pass

class ColumnDropper(BasePreprocess):
    def __init__(self, columns_to_drop): 
        self.columns_to_drop = columns_to_drop
    
    def transform(self, X):
        return X.drop(columns=self.columns_to_drop, errors='ignore')

class Transformer(BasePreprocess):
    def __init__(self, cat_cols, num_cols):
        self.cat_cols = cat_cols
        self.num_cols = num_cols

    def fit(self, X, y=None):
        self.transformer_ = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), self.cat_cols),
                ('num', 'passthrough', self.num_cols)],
            remainder='drop')
        self.transformer_.fit(X)
        return self
    
    def transform(self, X):
        return self.transformer_.transform(X)