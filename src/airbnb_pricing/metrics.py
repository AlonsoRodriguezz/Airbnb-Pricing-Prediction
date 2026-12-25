from abc import ABC, abstractmethod
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, root_mean_squared_log_error, median_absolute_error

class BaseMetrics(ABC):
    @abstractmethod
    def compute(self, y_true, y_pred):
        pass

class MAE(BaseMetrics):
    def compute(self, y_true, y_pred):
        return mean_absolute_error(y_true, y_pred)

class R2(BaseMetrics):
    def compute(self, y_true, y_pred):
        return r2_score(y_true, y_pred)

class RMSE(BaseMetrics):
    def compute(self, y_true, y_pred):
        return root_mean_squared_error(y_true, y_pred)

class RMSLE(BaseMetrics):
    def compute(self, y_true, y_pred):
        return root_mean_squared_log_error(y_true, y_pred)

class MedianAE(BaseMetrics):
    def compute(self, y_true, y_pred):
        return median_absolute_error(y_true, y_pred)

class Results:
    def generate_results(self, y_true, y_pred):
        results = {
            'MAE': MAE().compute(y_true, y_pred),
            'R2': R2().compute(y_true, y_pred),
            'RMSE': RMSE().compute(y_true, y_pred),
            'RMSLE': RMSLE().compute(y_true, y_pred),
            'MedianAE': MedianAE().compute(y_true, y_pred)
        }
        return results