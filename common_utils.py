from collections import OrderedDict
from aif360.metrics import ClassificationMetric
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score

def compute_metrics(
    dataset_true,
    dataset_pred,
    unprivileged_groups,
    privileged_groups,
    disp = True
):
    """ Compute the key metrics """
    classified_metric_pred = ClassificationMetric(
        dataset_true,
        dataset_pred,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups
    )
    metrics = OrderedDict()
    metrics["Balanced accuracy"] = 0.5 * (
        classified_metric_pred.true_positive_rate() +
        classified_metric_pred.true_negative_rate()
    )
    metrics["Statistical parity difference"] = classified_metric_pred.statistical_parity_difference()
    metrics["Disparate impact"] = classified_metric_pred.disparate_impact()
    metrics["Average odds difference"] = classified_metric_pred.average_odds_difference()
    metrics["Equal opportunity difference"] = classified_metric_pred.equal_opportunity_difference()
    metrics["Theil index"] = classified_metric_pred.theil_index()

    if disp:
        for k in metrics:
            print("%s = %.4f" % (k, metrics[k]))

    return metrics


def evaluate(pipe, X_, y_):
    y_pred = pipe.predict(X_)
    y_proba = pipe.predict_proba(X_)[:, 1]
    return {
        "accuracy": accuracy_score(y_, y_pred),
        "f1 (>50K)": f1_score(y_, y_pred),
        "roc_auc": roc_auc_score(y_, y_proba),
        "precision (>50K)": precision_score(y_, y_pred),
        "recall (>50K)": recall_score(y_, y_pred)
    }
