
from ABC import abc, abstractmethod
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

#parent class for training
class BaseTrain(abc):
    @abstractmethod
    def method_1(self):
        pass

# model selection class
class model_selection(BaseTrain):
    def model_training(self):
        pass

# CV selection class
class cross_validation(BaseTrain):
    def cross_validation(self):
        n_splits = [5, 10, 15, 20]

        # for n in n_splits:
            # cv = StratifiedKFold(n_splits = n, shuffle = True, random_state = 19)
        
        # return the best cv

        pass


# hyperparameter tuning class

class hyperparameter_tuning(BaseTrain):
    def hyperparameter_tuning(self):

        #define the hyperparameter tuning scheme
        #RandomizedSearchCV /  Optuna?
        # param_grid = {
        # }

        pass

class Train:
    def __init__(self, x1, x2):
        self.x1 = x1
        self.x2 = x2

    def method_1(self):
        pass