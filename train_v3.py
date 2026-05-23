import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, log_loss
import matplotlib.pyplot as plt
import optuna
#import seaborn as sns
import os

# Configuration
DATA_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\train.csv\train.csv"
TEST_DATA_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\test.csv"
SUBMISSION_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\submission_AD.csv"
EMBEDDING_DIM = 384  # Dimension for 'all-MiniLM-L6-v2'
BATCH_SIZE = 256
EPOCHS = 10
LEARNING_RATE = 0.0005
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_and_preprocess():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Handle missing values
    df['question1'] = df['question1'].fillna("")
    df['question2'] = df['question2'].fillna("")
    
    print("Loading Sentence Transformer model...")
    model_st = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
    
    print("Encoding questions (this may take a few minutes)...")
    q1_embeddings = model_st.encode(df['question1'].tolist(), show_progress_bar=True, convert_to_numpy=True)
    q2_embeddings = model_st.encode(df['question2'].tolist(), show_progress_bar=True, convert_to_numpy=True)
    
    labels = df['is_duplicate'].values
    
    return train_test_split(q1_embeddings, q2_embeddings, labels, test_size=0.2, random_state=42)

class SiameseNetwork(nn.Module):
    def __init__(self, input_dim, branch_layers, classifier_layers, dropout_rate=0.2):
        super(SiameseNetwork, self).__init__()
        
        # Build Shared Branch
        layers = []
        last_dim = input_dim
        for units in branch_layers:
            layers.append(nn.Linear(last_dim, units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            last_dim = units
        self.branch = nn.Sequential(*layers)
        
        # Build Classifier (input is 2 * branch output dim because of diff + prod)
        clf_layers = []
        last_dim = last_dim * 2 
        for units in classifier_layers:
            clf_layers.append(nn.Linear(last_dim, units))
            clf_layers.append(nn.ReLU())
            clf_layers.append(nn.Dropout(dropout_rate))
            last_dim = units
        
        clf_layers.append(nn.Linear(last_dim, 1))
        clf_layers.append(nn.Sigmoid())
        self.classifier = nn.Sequential(*clf_layers)

    def forward(self, q1, q2):
        out1 = self.branch(q1)
        out2 = self.branch(q2)
        
        # Capture both distance and similarity
        diff = torch.abs(out1 - out2)
        prod = out1 * out2
        
        # Combine them (note: this would require updating self.classifier input_dim to 256 * 2)
        combined = torch.cat((diff, prod), dim=1)
        return self.classifier(combined)


def evaluate(model, loader):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for q1, q2, labels in loader:
            q1, q2 = q1.to(DEVICE), q2.to(DEVICE)
            outputs = model(q1, q2).squeeze()
            probs = outputs.cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    ll = log_loss(all_labels, all_probs)
    return acc, cm, ll

def plot_history(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def objective(trial, train_loader, val_loader):
    # 1. Suggest Hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
    
    # Suggest Branch Architecture
    n_branch = trial.suggest_int("n_branch", 1, 3)
    branch_layers = [trial.suggest_int(f"branch_u{i}", 128, 512) for i in range(n_branch)]
    
    # Suggest Classifier Architecture
    n_clf = trial.suggest_int("n_clf", 1, 2)
    classifier_layers = [trial.suggest_int(f"clf_u{i}", 64, 256) for i in range(n_clf)]
    
    # 2. Setup model
    model = SiameseNetwork(EMBEDDING_DIM, branch_layers, classifier_layers, dropout_rate=dropout_rate).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCELoss()
    
    # 3. Short training run for optimization (3 epochs)
    for _ in range(3):
        model.train()
        for q1, q2, labels in train_loader:
            q1, q2, labels = q1.to(DEVICE), q2.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(q1, q2).squeeze()
            criterion(outputs, labels).backward()
            optimizer.step()
            
    _, _, ll = evaluate(model, val_loader)
    return ll  # Minimize log loss for better generalization

if __name__ == "__main__":
    # Prepare Data
    q1_train, q1_test, q2_train, q2_test, y_train, y_test = load_and_preprocess()
    
    train_ds = TensorDataset(torch.FloatTensor(q1_train), torch.FloatTensor(q2_train), torch.FloatTensor(y_train))
    test_ds = TensorDataset(torch.FloatTensor(q1_test), torch.FloatTensor(q2_test), torch.FloatTensor(y_test))
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    print("\n--- Starting Hyperparameter Optimization (Optuna) ---")
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, train_loader, test_loader), n_trials=20)
    
    print("\nBest Parameters Found:")
    print(study.best_params)
    
    # Reconstruct best architecture from study
    best_lr = study.best_params['lr']
    best_wd = study.best_params['weight_decay']
    best_dr = study.best_params['dropout_rate']
    best_branch = [study.best_params[f"branch_u{i}"] for i in range(study.best_params['n_branch'])]
    best_clf = [study.best_params[f"clf_u{i}"] for i in range(study.best_params['n_clf'])]

    # Initialize Final Model with best parameters
    model = SiameseNetwork(EMBEDDING_DIM, best_branch, best_clf, dropout_rate=best_dr).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=best_lr, weight_decay=best_wd)

    # Initial metrics (Before training)
    print("\n--- Evaluating Randomly Initialized Model ---")
    pre_acc, pre_cm, pre_ll = evaluate(model, test_loader)
    print(f"Initial Accuracy: {pre_acc:.4f}")
    print(f"Initial Log Loss: {pre_ll:.4f}")
    print("Initial Confusion Matrix:")
    print(pre_cm)

    # Training Loop
    train_losses = []
    val_losses = []
    
    # Early Stopping params
    patience = 3
    best_val_loss = float('inf')
    early_stop_counter = 0

    print("\nStarting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        for q1, q2, labels in train_loader:
            q1, q2, labels = q1.to(DEVICE), q2.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(q1, q2).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Simple validation loss check
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for q1, q2, labels in test_loader:
                q1, q2, labels = q1.to(DEVICE), q2.to(DEVICE), labels.to(DEVICE)
                outputs = model(q1, q2).squeeze()
                val_loss = criterion(outputs, labels)
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Early Stopping Check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), "best_siamese_model.pt")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    # Load best model for final evaluation
    model.load_state_dict(torch.load("best_siamese_model.pt"))

    print("\n--- Final Performance Comparison ---")
    train_acc, _, train_ll = evaluate(model, train_loader)
    print(f"Final Train Accuracy: {train_acc:.4f} | Train Log Loss: {train_ll:.4f}")

    # Final metrics (After training)
    print("\n--- Evaluating Trained Model ---")
    post_acc, post_cm, post_ll = evaluate(model, test_loader)
    print(f"Final Accuracy: {post_acc:.4f}")
    print(f"Final Log Loss: {post_ll:.4f}")
    print("Final Confusion Matrix:")
    print(post_cm)

    # Plot results
    plot_history(train_losses, val_losses)

    # --- Test Set Prediction and Submission Generation ---
    print("\n--- Generating Predictions for Test Set ---")
    df_test = pd.read_csv(TEST_DATA_PATH)
    df_test['question1'] = df_test['question1'].fillna("")
    df_test['question2'] = df_test['question2'].fillna("")

    print("Encoding test questions...")
    st_model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
    q1_test_emb = st_model.encode(df_test['question1'].tolist(), show_progress_bar=True, convert_to_numpy=True)
    q2_test_emb = st_model.encode(df_test['question2'].tolist(), show_progress_bar=True, convert_to_numpy=True)

    test_tensor_ds = TensorDataset(torch.FloatTensor(q1_test_emb), torch.FloatTensor(q2_test_emb))
    test_tensor_loader = DataLoader(test_tensor_ds, batch_size=BATCH_SIZE)

    model.eval()
    test_probs = []
    print("Running inference...")
    with torch.no_grad():
        for q1, q2 in test_tensor_loader:
            q1, q2 = q1.to(DEVICE), q2.to(DEVICE)
            outputs = model(q1, q2).squeeze()
            # Handle case where batch size is 1
            if outputs.dim() == 0:
                test_probs.append(outputs.item())
            else:
                test_probs.extend(outputs.cpu().numpy())

    df_test['is_duplicate'] = test_probs
    df_test[['test_id', 'is_duplicate']].to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission successfully saved to {SUBMISSION_PATH}")
