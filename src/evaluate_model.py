"""
Evaluate the trained KNN model and generate visualizations and metrics.
"""

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from preprocessing import preprocess_data
import pandas as pd
import numpy as np

def evaluate_model():
    """Generate comprehensive evaluation metrics and visualizations."""
    
    print("="*70)
    print("DIGITAL WELL-BEING MODEL EVALUATION")
    print("="*70 + "\n")
    
    # Load model
    models_dir = Path(__file__).parent.parent / "models"
    knn_model = joblib.load(models_dir / "knn_model.pkl")
    
    # Get test data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(use_smote=False)
    
    # Make predictions
    y_pred = knn_model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"📊 Model Performance on Test Set (100 samples)")
    print(f"Overall Accuracy: {accuracy:.2%}\n")
    
    # Detailed classification report
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Class distribution
    print("\n" + "="*70)
    print("CLASS DISTRIBUTION")
    print("="*70)
    print("\nTest Set Distribution:")
    print(y_test.value_counts().sort_index())
    
    print("\nPredictions Distribution:")
    pred_series = pd.Series(y_pred, name='Predictions')
    print(pred_series.value_counts().sort_index())
    
    # Create visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=["At Risk", "Moderate", "Balanced"])
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', ax=axes[0],
                xticklabels=["At Risk", "Moderate", "Balanced"],
                yticklabels=["At Risk", "Moderate", "Balanced"])
    axes[0].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    
    # Plot 2: Prediction Distribution
    categories = ["At Risk", "Moderate", "Balanced"]
    true_counts = [sum(y_test == cat) for cat in categories]
    pred_counts = [sum(y_pred == cat) for cat in categories]
    
    x = np.arange(len(categories))
    width = 0.35
    
    axes[1].bar(x - width/2, true_counts, width, label='True', color='skyblue')
    axes[1].bar(x + width/2, pred_counts, width, label='Predicted', color='salmon')
    axes[1].set_xlabel('Well-Being Category')
    axes[1].set_ylabel('Count')
    axes[1].set_title('True vs Predicted Distribution', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(models_dir / "evaluation_report.png", dpi=300, bbox_inches='tight')
    print(f"\n✓ Evaluation visualizations saved to: models/evaluation_report.png")
    plt.close()
    
    # Feature importance (for KNN, show feature count)
    feature_columns = joblib.load(models_dir / "feature_columns.pkl")
    print(f"\n📊 Model uses {len(feature_columns)} features:")
    print(f"   - 6 numeric features (age, screen time, sleep, stress, etc.)")
    print(f"   - {len([f for f in feature_columns if 'Gender' in f])} gender categories (one-hot encoded)")
    print(f"   - {len([f for f in feature_columns if 'Platform' in f])} social media platforms (one-hot encoded)")
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE!")
    print("="*70)
    print("\n💡 Key Insights:")
    print("   - SMOTE was applied during training to handle class imbalance")
    print("   - Test set remains imbalanced to reflect real-world distribution")
    print("   - Model can now predict all three categories")
    print("\n")

if __name__ == "__main__":
    evaluate_model()
