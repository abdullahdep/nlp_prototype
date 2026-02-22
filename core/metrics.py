from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np


def evaluate(model, X_test, y_test):
    """Evaluate model predictions"""
    try:
        y_pred = model.predict(X_test)
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        elif len(y_pred.shape) > 1:
            y_pred = (y_pred > 0.5).astype(int)
    except:
        y_pred = model.predict(X_test)

    return classification_report(y_test, y_pred)


def evaluate_detailed(model, X_test, y_test):
    """Detailed evaluation with multiple metrics"""
    try:
        y_pred = model.predict(X_test)
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        elif len(y_pred.shape) > 1:
            y_pred = (y_pred > 0.5).astype(int)
    except:
        y_pred = model.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred)
    }
    
    return metrics


def get_metrics_summary(metrics):
    """Format metrics as string summary"""
    summary = f"""
Accuracy:  {metrics['accuracy']:.4f}
Precision: {metrics['precision']:.4f}
Recall:    {metrics['recall']:.4f}
F1-Score:  {metrics['f1']:.4f}

Classification Report:
{metrics['classification_report']}
"""
    return summary