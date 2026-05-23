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
    def __init__(self, input_dim, branch_layers, dropout_rate=0.2):
        super(SiameseNetwork, self).__init__()
        
        # Build Shared Branch (The Bi-Encoder Backbone)
        layers = []
        last_dim = input_dim
        for units in branch_layers:
            layers.append(nn.Linear(last_dim, units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            last_dim = units
        self.branch = nn.Sequential(*layers)
        
        # Learned scaling parameters to map cosine similarity to a probability distribution
        self.temperature = nn.Parameter(torch.tensor([10.0])) 
        self.bias = nn.Parameter(torch.tensor([-5.0]))

    def forward(self, q1, q2):
        # Encode inputs independently
        u = self.branch(q1)
        v = self.branch(q2)
        
        # Compute Cosine Similarity
        # (u * v).sum / (||u|| * ||v||)
        cos_sim = torch.sum(u * v, dim=1) / (torch.norm(u, dim=1) * torch.norm(v, dim=1) + 1e-8)
        
        # Map [-1, 1] similarity to [0, 1] probability using a learnable sigmoid shift
        return torch.sigmoid(cos_sim * self.temperature + self.bias)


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
    
    # Suggest Deep Branch Architecture (Unified depth for Bi-Encoder)
    n_branch = trial.suggest_int("n_layers", 2, 5)
    branch_layers = [trial.suggest_int(f"branch_u{i}", 128, 512) for i in range(n_branch)]
    
    # 2. Setup model
    model = SiameseNetwork(EMBEDDING_DIM, branch_layers, dropout_rate=dropout_rate).to(DEVICE)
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
    best_branch = [study.best_params[f"branch_u{i}"] for i in range(study.best_params['n_layers'])]

    # Initialize Final Model with best parameters
    model = SiameseNetwork(EMBEDDING_DIM, best_branch, dropout_rate=best_dr).to(DEVICE)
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

    # Bi-Encoder Optimization: Encode unique questions only
    unique_questions = pd.Series(pd.concat([df_test['question1'], df_test['question2']]).unique())
    print(f"Total unique questions to encode: {len(unique_questions)}")
    
    st_model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
    unique_embeddings = st_model.encode(unique_questions.tolist(), show_progress_bar=True, convert_to_numpy=True)
    
    # Map embeddings back to the original pairs
    q_map = dict(zip(unique_questions, unique_embeddings))
    
    print("Mapping embeddings and preparing test loader...")
    # Using generator to save memory during mapping
    q1_test_emb = np.stack([q_map[q] for q in df_test['question1']])
    q2_test_emb = np.stack([q_map[q] for q in df_test['question2']])

    test_tensor_ds = TensorDataset(torch.as_tensor(q1_test_emb, dtype=torch.float32), 
                                   torch.as_tensor(q2_test_emb, dtype=torch.float32))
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
