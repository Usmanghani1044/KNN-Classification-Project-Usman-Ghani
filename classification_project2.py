# Project 2: Data Classification Using AI
# Author: Usman Ghani
# Powered by DecodeLabs

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score

def run_classification_pipeline():
    print("Initializing DecodeLabs Project 2: Data Classification...\n")


    # 1. INPUT PHASE: Data Loading & Preparation

    print("[1/3] Loading and preparing the Iris Benchmark dataset...")
    
    # Load the 150 balanced samples of Iris data 
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Structural Integrity Split: 80% Training, 20% Testing with a random shuffle 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, shuffle=True)

    # The Gatekeeper Rule: Scaling to achieve Mean = 0, Variance = 1 
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

   
    # 2. PROCESS PHASE: The Algorithm (KNN)

    print("[2/3] Training the K-Nearest Neighbors Algorithm...")
    
    # Instantiate the model with K=5 
    model = KNeighborsClassifier(n_neighbors=5)
    
    # Fit the model (Memorize the map) 
    model.fit(X_train_scaled, y_train)

    # Predict using the testing data 
    predictions = model.predict(X_test_scaled)

  
    # 3. OUTPUT PHASE: Validation & Diagnostics
  
    print("[3/3] Generating Output Diagnostics...\n")
    print("=== OUTPUT VALIDATION ===")
    
    # Generate the Diagnostic Tool: Confusion Matrix 
    conf_matrix = confusion_matrix(y_test, predictions)
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\n")

    # Calculate the Strategic Trade-off: F1 Score (Harmonic Mean) 
    f1 = f1_score(y_test, predictions, average='macro')
    print(f"F1 Score (The Harmonic Mean): {f1:.4f}")

if __name__ == "__main__":
    run_classification_pipeline()