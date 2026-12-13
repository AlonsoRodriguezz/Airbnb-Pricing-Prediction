from ABC import abc, abstractmethod
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score, roc_auc_score

class BaseTest(abc):
    @abstractmethod
    def generate_results(self):
        pass

class Accuracy(BaseTest):

    def accuracy(self):
        return accuracy_score(self.y_true, self.y_pred)

class Precision(BaseTest):

    def precision(self):
        return precision_score(self.y_true, self.y_pred)

class Recall(BaseTest):

    def recall(self):
        return recall_score(self.y_true, self.y_pred)
class F1Score(BaseTest):

    def f1(self):
        return f1_score(self.y_true, self.y_pred)
class ROCAUC(BaseTest):

    def ROC(self):
        return roc_auc_score(self.y_true, self.y_pred)

class ConfusionMatrix(BaseTest):

    def confmat(self):
        return confusion_matrix(self.y_true, self.y_pred)

class Test:
    def __init__(self, x1, x2):
        self.y_true = x1
        self.y_pred = x2

    def generate_results(self):
        results = {
            'confusion_matrix': ConfusionMatrix().confmat(),
            'accuracy': Accuracy().accuracy(),
            'f1_score': F1Score().f1(),
            'precision': Precision().precision(),
            'recall': Recall().recall(),
            'roc_auc': ROCAUC().ROC()
        }

        return results
