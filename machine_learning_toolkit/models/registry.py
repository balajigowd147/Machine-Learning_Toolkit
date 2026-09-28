from .classification.logistic_regression import (
    train_model as logistic_regression
)

from .classification.decision_tree import (
    train_model as decision_tree_classifier
)

from .classification.random_forest import (
    train_model as random_forest_classifier
)

from .classification.extra_trees import (
    train_model as extra_trees_classifier
)

from .classification.gradient_boosting import (
    train_model as gradient_boosting_classifier
)

from .classification.hist_gradient_boosting import (
    train_model as hist_gradient_boosting_classifier
)

from .classification.knn import (
    train_model as knn_classifier
)

from .classification.svm import (
    train_model as svm_classifier
)

from .classification.naive_bayes import (
    train_model as naive_bayes
)


from .regression.linear_regression import (
    train_model as linear_regression
)

from .regression.ridge import (
    train_model as ridge
)

from .regression.lasso import (
    train_model as lasso
)

from .regression.elastic_net import (
    train_model as elastic_net
)

from .regression.decision_tree import (
    train_model as decision_tree_regressor
)

from .regression.random_forest import (
    train_model as random_forest_regressor
)

from .regression.extra_trees import (
    train_model as extra_trees_regressor
)

from .regression.gradient_boosting import (
    train_model as gradient_boosting_regressor
)

from .regression.hist_gradient_boosting import (
    train_model as hist_gradient_boosting_regressor
)

from .regression.knn import (
    train_model as knn_regressor
)

from .regression.svm import (
    train_model as svm_regressor
)


CLASSIFICATION_MODELS = {

    "Logistic Regression":
        logistic_regression,

    "Decision Tree":
        decision_tree_classifier,

    "Random Forest":
        random_forest_classifier,

    "Extra Trees":
        extra_trees_classifier,

    "Gradient Boosting":
        gradient_boosting_classifier,

    "HistGradientBoosting":
        hist_gradient_boosting_classifier,

    "KNN":
        knn_classifier,

    "SVM":
        svm_classifier,

    "Naive Bayes":
        naive_bayes
}


REGRESSION_MODELS = {

    "Linear Regression":
        linear_regression,

    "Ridge":
        ridge,

    "Lasso":
        lasso,

    "ElasticNet":
        elastic_net,

    "Decision Tree":
        decision_tree_regressor,

    "Random Forest":
        random_forest_regressor,

    "Extra Trees":
        extra_trees_regressor,

    "Gradient Boosting":
        gradient_boosting_regressor,

    "HistGradientBoosting":
        hist_gradient_boosting_regressor,

    "KNN":
        knn_regressor,

    "SVR":
        svm_regressor
}