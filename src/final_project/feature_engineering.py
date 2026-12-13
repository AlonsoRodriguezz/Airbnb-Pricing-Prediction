from abc import ABC, abstractmethod

class FeatureEngineering(abc):
    @abstractmethod
    def feature_1(self):
        pass

    @abstractmethod
    def feature_2(self):
        pass

    @abstractmethod
    def feature_3(self):
        pass


class Feature1_generator(FeatureEngineering):
    def feature_1():
        # instructions to construct the feature
        pass

class Feature2_generator(FeatureEngineering):
    def feature_2():
        # instructions to construct the feature
        pass

class Feature3_generator(FeatureEngineering):
    def feature_3():
        # instructions to construct the feature
        pass

class Feature4_generator(FeatureEngineering):
    def feature_4():
        # instructions to construct the feature
        pass

class Feature5_generator(FeatureEngineering):
    def feature_5():
        # instructions to construct the feature
        pass