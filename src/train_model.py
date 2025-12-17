

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import preprocess_data, get_feature_columns

def train_knn_model(k=5):
    """
    Train a KNN classifier on the social media wellbeing dataset.

    Parameters:
        k (int): Number of neighbors for KNN.
    
    Saves:
        - KNN model to '../models/knn_model.pkl'
        - Scaler to '../models/scaler.pkl'
        - Feature columns to '../models/feature_columns.pkl'
        - Confusion matrix plot to '../models/confusion_matrix.png'
    """
    print("="*70)
    print("TRAINING KNN MODEL FOR DIGITAL WELL-BEING PREDICTION")
    print("="*70 + "\n")
    
    # Preprocess data with SMOTE
    X_train, X_test, y_train, y_test, scaler = preprocess_data(use_smote=True)

    # Initialize and train KNN
    print(f"\nTraining KNN with k={k} neighbors...")
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    print("✓ Training complete!\n")

    # Evaluate on test set
    y_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("="*70)
    print("MODEL EVALUATION RESULTS")
    print("="*70)
    print(f"\n📊 Overall Accuracy: {acc:.2%}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=["At Risk", "Moderate", "Balanced"])
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["At Risk", "Moderate", "Balanced"],
                yticklabels=["At Risk", "Moderate", "Balanced"])
    plt.title('Confusion Matrix - Digital Well-Being Prediction')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    # Save confusion matrix
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)  # Create folder if it doesn't exist
    
    plt.savefig(models_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
    print(f"\n✓ Confusion matrix saved to: models/confusion_matrix.png")
    plt.close()

    # Get feature names using the preprocessing module
    feature_columns = get_feature_columns()

    # Save all model artifacts
    joblib.dump(knn, models_dir / "knn_model.pkl")
    joblib.dump(scaler, models_dir / "scaler.pkl")
    joblib.dump(feature_columns, models_dir / "feature_columns.pkl")
    
    print("\n" + "="*70)
    print("MODEL ARTIFACTS SAVED")
    print("="*70)
    print("✓ KNN model saved to: models/knn_model.pkl")
    print("✓ Scaler saved to: models/scaler.pkl")
    print("✓ Feature columns saved to: models/feature_columns.pkl")
    print("\n🎉 Training completed successfully!\n")

# Run training when script is executed directly
if __name__ == "__main__":
    train_knn_model(k=5)
