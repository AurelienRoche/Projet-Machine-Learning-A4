"""Final model configurations, chosen by cross-validation in notebooks 03, 04 and 05."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.secom import make_pipeline, SEED


def b0():
    """B0: always predicts the class prior (notebook 03)."""
    return DummyClassifier(strategy="prior")


def b1():
    """B1: L2 logistic regression on all non-constant features (notebook 03)."""
    return make_pipeline(LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED))


def b1_plus():
    """B1+: L1 logistic regression, C = 0.01, keeps about 6 sensors (notebook 04)."""
    return make_pipeline(LogisticRegression(C=0.01, l1_ratio=1, solver="liblinear", class_weight="balanced",
                                            max_iter=5000, random_state=SEED))


FINAL_NAME = "Random forest"


def final_model():
    """Final model: tuned random forest, highest CV AP in notebook 05."""
    return make_pipeline(RandomForestClassifier(n_estimators=300, max_depth=None, max_features="sqrt",
                                                min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED))
