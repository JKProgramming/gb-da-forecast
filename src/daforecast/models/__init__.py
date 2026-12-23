"""The models. Each has fit(train) and predict(rows), and predict returns p10, p50, p90 in GBP/MWh."""
from .base import MAIN_TARGETS, average, blend
from .gbm import GBMQuantileModel
from .forest import ExtraTreesModel
from .linear import LassoModel
from .naive import NaiveModel
from .similar import SimilarDaysModel
