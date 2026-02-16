import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import pandas as pd
import torch



def evaluate_model(model, X, y_true, label_encoder, model_name="Model"):
    print(f"Evaluation for {model_name}")
    
    y_pred = model.predict(X)
    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=label_encoder.classes_
    ))
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )
    
    print("\nConfusion Matrix:")
    print(cm_df)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.show()
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X)
        try:
            roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr")
            print(f"\nROC-AUC (OVR): {roc_auc:.4f}")
        except:
            print("\nROC-AUC could not be computed.")
    
    print("\n")

def get_misclassified(model, X, y_true, X_text, label_encoder):
    y_pred = model.predict(X)
    
    mis_idx = np.where(y_pred != y_true)[0]
    
    results = pd.DataFrame({
        "question": X_text.iloc[mis_idx].values,
        "true_label": label_encoder.inverse_transform(y_true[mis_idx]),
        "predicted_label": label_encoder.inverse_transform(y_pred[mis_idx])
    })
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        max_probs = probs.max(axis=1)
        results["confidence"] = max_probs[mis_idx]
    
    return results.sort_values("confidence", ascending=False) # highest confidence first

def evaluate_bert_model(trainer, dataset, label_encoder, model_name="BERT Model"):
    print(f"Evaluation for {model_name}")
    preds_output = trainer.predict(dataset)
    logits = preds_output.predictions
    y_true = np.array(dataset['label'])
    y_pred = np.argmax(logits, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))
    
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    
    print("\nConfusion Matrix:")
    print(cm_df)
    plt.figure(figsize=(7,5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.show()
    try:
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
        roc_auc = roc_auc_score(y_true, probs, multi_class="ovr")
        print(f"\nROC-AUC (OVR): {roc_auc:.4f}")
    except:
        print("\nROC-AUC could not be computed.")
    
    print("\n")

def get_misclassified_bert(trainer, dataset, X_text, label_encoder):
    preds_output = trainer.predict(dataset)
    logits = preds_output.predictions
    y_true = np.array(dataset['label'])
    y_pred = np.argmax(logits, axis=1)
    
    mis_idx = np.where(y_pred != y_true)[0]
    
    # Confidence = max softmax probability
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    max_probs = probs.max(axis=1)
    
    results = pd.DataFrame({
        "question": X_text.iloc[mis_idx].values,
        "true_label": label_encoder.inverse_transform(y_true[mis_idx]),
        "predicted_label": label_encoder.inverse_transform(y_pred[mis_idx]),
        "confidence": max_probs[mis_idx]
    })
    
    return results.sort_values("confidence", ascending=False)