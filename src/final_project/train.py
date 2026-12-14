from abc import ABC, abstractmethod
from pathlib import Path
import joblib
import numpy as np
import optuna
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

#parent class for training
class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass

class LGBM(BaseModel):
    def __init__(self, steps, params, seed):
        self.params = params
        self.seed = seed
        regressor = TransformedTargetRegressor(
            regressor=LGBMRegressor(random_state=self.seed,**self.params), 
            func=np.log1p,
            inverse_func=np.expm1)
        self.pipe = Pipeline([*steps, ('model', regressor)])

    def hyperparameter_tuning(self, X_train, y_train, groups, n_trials=30):
        cv = GroupKFold(n_splits=5)

        def objective(trial):
            params = {
                'model__regressor__n_estimators': trial.suggest_int('n_estimators', 200, 1000),
                'model__regressor__learning_rate': trial.suggest_float('learning_rate', 0.02, 0.15, log=True),
                'model__regressor__num_leaves': trial.suggest_int('num_leaves', 20, 120),
                'model__regressor__min_child_samples': trial.suggest_int('min_child_samples', 10, 80),
                'model__regressor__subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'model__regressor__colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0)
                }
            pipe = clone(self.pipe).set_params(**params)
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, groups=groups, scoring='neg_mean_absolute_error', n_jobs=-1)
            return -scores.mean()
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        self.params = study.best_params
        self.pipe.set_params(**{f'model__regressor__{k}': v for k, v in self.params.items()})
        return self.params

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self.pipe

    def predict(self, X):
        return self.pipe.predict(X)

    def save_model(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, path)