from ABC import abc, abstractmethod
import pandas as pd
from sklearn.preprocessing import StandardScaler

class BasePreprocess(abc):
    @abstractmethod
    def method_1(self):
        pass

    @abstractmethod
    def method_2(self):
        pass

    @abstractmethod
    def method_3(self):
        pass


class Preprocess(BasePreprocess):
    def __init__(self, x1, x2):
        self.x1 = x1
        self.x2 = x2

    def method_1():
        pass

    def method_2():
        pass

    def method_3():
        pass