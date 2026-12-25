from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineering(ABC, BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    @abstractmethod
    def transform(self, X):
        pass

class PersonsPerBedroom(FeatureEngineering):
    def transform(self, X):
        return X.assign(persons_per_bedroom=X['person_capacity']/(X['bedrooms'] + 0.5))

class MetroToCenterRatio(FeatureEngineering):
    def transform(self, X):
        return X.assign(metro_to_center_ratio=X['metro_dist']/(X['dist'] + 0.1))

class LocationScore(FeatureEngineering):
    def transform(self, X):
        return X.assign(location_score=(X['attr_index_norm'] + X['rest_index_norm'])/2)

class HostTier(FeatureEngineering):
    def transform(self, X):
        return X.assign(host_tier=X['multi'] + 2 * X['biz'])

class RatingIndex(FeatureEngineering):
    def transform(self, X):
        return X.assign(rating_index=X['cleanliness_rating'] * X['guest_satisfaction_overall'] / 100)