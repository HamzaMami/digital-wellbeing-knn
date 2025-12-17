

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_and_clean_data(file_path=None):
    """
    Load and clean the raw dataset.

    Parameters:
        file_path (str or Path, optional): Path to the CSV dataset.
            If None, defaults to '../data/Mental_Health_and_Social_Media_Balance_Dataset_For_Ml_Project.csv'

    Returns:
        pd.DataFrame: Cleaned and preprocessed dataframe with Wellbeing labels
    """
    # Set default path if none provided
    if file_path is None:
        file_path = Path(__file__).parent.parent / "data" / "Mental_Health_and_Social_Media_Balance_Dataset_For_Ml_Project.csv"

    # Load dataset (semicolon-delimited)
    df = pd.read_csv(file_path, sep=';')
    
    # Clean column names (remove trailing semicolons and spaces)
    df.columns = df.columns.str.strip().str.rstrip(';')
    
    # Drop any unnamed columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Drop rows with missing values
    df = df.dropna()

    # Create Wellbeing label from Happiness_Index(1-10)
    def label_wellbeing(h):
        if h <= 4:
            return "At Risk"
        elif h <= 7:
            return "Moderate"
        else:
            return "Balanced"

    df['Wellbeing'] = df['Happiness_Index(1-10)'].apply(label_wellbeing)

    # Drop unnecessary columns
    df = df.drop(columns=['User_ID', 'Happiness_Index(1-10)'])

    # One-hot encode categorical features
    df = pd.get_dummies(df, columns=['Gender', 'Social_Media_Platform'])

    return df

def preprocess_data(file_path=None, use_smote=True):
    """
    Load and preprocess the social media wellbeing dataset for training.

    Parameters:
        file_path (str or Path, optional): Path to the CSV dataset.
            If None, defaults to '../data/Mental_Health_and_Social_Media_Balance_Dataset_For_Ml_Project.csv'
        use_smote (bool): Whether to apply SMOTE oversampling to balance classes. Default True.

    Returns:
        tuple: X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    # Load and clean data
    df = load_and_clean_data(file_path)

    # Split features and target
    X = df.drop(columns=['Wellbeing'])
    y = df['Wellbeing']

    # Train/test split (stratified to keep class distribution)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numeric features BEFORE SMOTE
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE to balance classes in training set
    if use_smote:
        print("Applying SMOTE to balance classes...")
        print(f"Before SMOTE - Training set distribution:")
        print(y_train.value_counts().sort_index())
        
        smote = SMOTE(random_state=42, k_neighbors=2)  # k_neighbors=2 for small minority class
        X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
        
        print(f"\nAfter SMOTE - Training set distribution:")
        print(y_train.value_counts().sort_index())

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def get_feature_columns(file_path=None):
    """
    Get the feature column names from the preprocessed dataset.

    Parameters:
        file_path (str or Path, optional): Path to the CSV dataset.

    Returns:
        list: Feature column names (excluding 'Wellbeing')
    """
    df = load_and_clean_data(file_path)
    return [col for col in df.columns if col != 'Wellbeing']

# For testing this script directly
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = preprocess_data()
    print("Preprocessing complete.")
    print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")
