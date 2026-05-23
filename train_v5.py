import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import confusion_matrix, accuracy_score, log_loss
import matplotlib.pyplot as plt
import gc
import optuna
import os
import sqlite3
from tqdm.auto import tqdm

# Set environment variable to optimize CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Configuration
DATA_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\train.csv\train.csv"
TEST_DATA_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\test.csv"
SUBMISSION_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\submission_AD.csv"
MODEL_NAME = 'jinaai/jina-embeddings-v5-text-small'
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
BATCH_SIZE = 256      # Reduced from 64 to resolve CUDA Out of Memory error
EPOCHS = 4           # Transformers converge quickly
LEARNING_RATE = 2e-5 # Fine-tuning learning rate
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 2      # Balanced for 20 processors and 32GB RAM; handles parallel tokenization

def load_and_preprocess(csv_path, table_name="data", db_path="quora_data.db"):
    # Clean up old database to ensure a fresh indexing run
    if os.path.exists(db_path):
        os.remove(db_path)
        
    conn = sqlite3.connect(db_path)
    print(f"Indexing {csv_path} into SQLite table '{table_name}'...")
    
    labels = []
    # Inspect header to detect if this is a train or test file
    header = pd.read_csv(csv_path, nrows=0)
    has_labels = 'is_duplicate' in header.columns
    cols = ['question1', 'question2'] + (['is_duplicate'] if has_labels else [])

    # Process CSV in chunks to keep RAM usage minimal
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=100000):
        chunk['question1'] = chunk['question1'].astype(str).replace('nan', '')
        chunk['question2'] = chunk['question2'].astype(str).replace('nan', '')
        chunk.to_sql(table_name, conn, if_exists='append', index=False)
        if has_labels:
            labels.extend(chunk['is_duplicate'].tolist())
    
    count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    conn.close()
    
    if has_labels:
        indices = np.arange(count)
        train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels)
        return db_path, table_name, train_idx, val_idx, np.array(labels)
    return db_path, table_name, np.arange(count), None, None

class QuoraDataset(torch.utils.data.Dataset):
    def __init__(self, db_path, table_name, indices, labels, tokenizer, max_len=128):
        self.db_path = db_path
        self.table_name = table_name
        self.indices = indices
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.conn = None # Connection initialized per worker process

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path)
        
        # rowid in SQLite is 1-based and matches insertion order
        row_id = int(self.indices[idx]) + 1
        cursor = self.conn.execute(f"SELECT question1, question2 FROM {self.table_name} WHERE rowid = ?", (row_id,))
        q1, q2 = cursor.fetchone()

        # Concatenate inputs before tokenization so tokenizer encodes a single sequence
        sep = getattr(self.tokenizer, 'sep_token', None) or getattr(self.tokenizer, 'eos_token', None) or ' [SEP] '
        concatenated = f"{str(q1)} {sep} {str(q2)}"

        encoded = self.tokenizer(
            concatenated,
            padding='max_length', truncation=True, 
            max_length=self.max_len, return_tensors="pt"
        )
        return {
            'input_ids': encoded['input_ids'].flatten(),
            'attention_mask': encoded['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx] if self.labels is not None else 0, dtype=torch.long)
        }

def create_sequence_classification_model(model_name, cache_dir=None, num_labels=2):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        trust_remote_code=True,
        #cache_dir=cache_dir,
        torch_dtype=(torch.float16 if torch.cuda.is_available() else torch.float32),
        local_files_only=True
    )
    # Attempt to enable gradient checkpointing if supported
    try:
        model.gradient_checkpointing_enable()
    except Exception:
        try:
            model.base_model.gradient_checkpointing_enable()
        except Exception:
            pass
    return model

def evaluate(model, loader):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            inputs, mask = batch['input_ids'].to(DEVICE), batch['attention_mask'].to(DEVICE)
            out = model(input_ids=inputs, attention_mask=mask)
            logits = out.logits
            # ensure stable numeric type for softmax
            logits = logits.to(torch.float32)
            probs_all = torch.softmax(logits, dim=1)
            probs_t = probs_all[:, 1]
            # move to CPU numpy and guard against NaN/inf
            probs = probs_t.cpu().numpy()
            probs = np.nan_to_num(probs, nan=1e-8, posinf=1-1e-8, neginf=1e-8)
            probs = np.clip(probs, 1e-12, 1.0 - 1e-12)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(batch['label'].cpu().numpy())
            del inputs, mask, out, logits, probs_all, probs_t, probs, preds
    return accuracy_score(all_labels, all_preds), confusion_matrix(all_labels, all_preds), log_loss(all_labels, all_probs)

def plot_history(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def objective(trial, train_data_info, val_data_info, tokenizer):
    lr = trial.suggest_float("lr", 1e-5, 5e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True)
    dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.3)
    
    # Use a standard sequence classification model instead of a siamese head
    model = create_sequence_classification_model(MODEL_NAME, num_labels=2).to(DEVICE)
    try:
        if hasattr(model.config, 'hidden_dropout_prob'):
            model.config.hidden_dropout_prob = dropout_rate
    except Exception:
        pass
    
    # Create loaders locally to ensure cleanup after trial
    _train_ds = QuoraDataset(*train_data_info, tokenizer)
    _val_ds = QuoraDataset(*val_data_info, tokenizer)
    _train_loader = DataLoader(_train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    _val_loader = DataLoader(_val_ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

    _optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    try:
        for epoch in range(1):
            model.train()
            pbar = tqdm(_train_loader, desc=f"Trial {trial.number} Training", leave=False)
            for batch in pbar:
                _optimizer.zero_grad()
                inputs, mask, target = batch['input_ids'].to(DEVICE), batch['attention_mask'].to(DEVICE), batch['label'].to(DEVICE)
                out = model(input_ids=inputs, attention_mask=mask)
                logits = out.logits
                loss = criterion(logits, target)
                loss.backward()
                _optimizer.step()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                del inputs, mask, target, out, logits, loss
                
        _, _, ll = evaluate(model, _val_loader)
        return ll
    finally:
        # Aggressive cleanup for Optuna trials
        model.cpu()
        del model, _optimizer, _train_loader, _val_loader, _train_ds, _val_ds
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)
    # Decoder models often lack a pad_token; we use the eos_token as the pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    db_path, table_name, train_idx, test_idx, labels = load_and_preprocess(DATA_PATH, table_name="train_data")
    
    train_info = (db_path, table_name, train_idx, labels[train_idx])
    test_info = (db_path, table_name, test_idx, labels[test_idx])

    print("\n--- Starting Hyperparameter Optimization (Optuna) ---")
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, train_info, test_info, tokenizer), n_trials=10)
    
    # Create persistent loaders for final training
    train_ds = QuoraDataset(*train_info, tokenizer)
    test_ds = QuoraDataset(*test_info, tokenizer)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

    print("\nBest Parameters Found:")
    print(study.best_params)
    
    # Reconstruct best architecture from study
    best_lr = study.best_params['lr']
    best_wd = study.best_params['weight_decay']
    best_dr = study.best_params['dropout_rate']
    model = create_sequence_classification_model(MODEL_NAME, num_labels=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=best_lr, weight_decay=best_wd)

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
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        for batch in pbar:
            optimizer.zero_grad()
            inputs, mask, target = batch['input_ids'].to(DEVICE), batch['attention_mask'].to(DEVICE), batch['label'].to(DEVICE)
            out = model(input_ids=inputs, attention_mask=mask)
            logits = out.logits
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            del inputs, mask, target, out, logits, loss
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Simple validation loss check
        model.eval()
        total_val_loss = 0
        v_pbar = tqdm(test_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False)
        with torch.no_grad():
            for batch in v_pbar:
                inputs, mask, target = batch['input_ids'].to(DEVICE), batch['attention_mask'].to(DEVICE), batch['label'].to(DEVICE)
                out = model(input_ids=inputs, attention_mask=mask)
                logits = out.logits
                val_loss = criterion(logits, target)
                total_val_loss += val_loss.item()
                v_pbar.set_postfix(loss=f"{val_loss.item():.4f}")
                del inputs, mask, target, out, logits, val_loss
        
        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Early Stopping Check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

        # Clean cache after each epoch
        gc.collect()
        torch.cuda.empty_cache()

    # Load best model for final evaluation
    model.load_state_dict(torch.load("best_model.pt"))

    print("\n--- Final Performance Comparison ---")
    train_acc, _, train_ll = evaluate(model, train_loader)
    print(f"Final Train Accuracy: {train_acc:.4f} | Train Log Loss: {train_ll:.4f}")

    print("\n--- Evaluating Trained Model ---")
    post_acc, post_cm, post_ll = evaluate(model, test_loader)
    print(f"Final Accuracy: {post_acc:.4f}")
    print(f"Final Log Loss: {post_ll:.4f}")
    print("Final Confusion Matrix:")
    print(post_cm)

    # Plot results
    #plot_history(train_losses, val_losses)

    # --- Test Set Prediction and Submission Generation ---
    print("\n--- Generating Predictions for Test Set ---")
    # Index the test set into SQLite chunk-by-chunk to save memory
    db_test, table_test, idx_test, _, _ = load_and_preprocess(TEST_DATA_PATH, table_name="test_data", db_path="quora_test.db")
    
    test_ds_final = QuoraDataset(db_test, table_test, idx_test, None, tokenizer)
    test_loader_final = DataLoader(test_ds_final, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

    model.eval()
    test_probs = []
    print("Running inference...")
    with torch.no_grad():
        inf_pbar = tqdm(test_loader_final, desc="Inference", leave=False)
        for batch in inf_pbar:
            out = model(input_ids=batch['input_ids'].to(DEVICE), attention_mask=batch['attention_mask'].to(DEVICE))
            logits = out.logits
            logits = logits.to(torch.float32)
            probs_all = torch.softmax(logits, dim=1)
            probs_t = probs_all[:, 1]
            probs_np = probs_t.cpu().numpy()
            probs_np = np.nan_to_num(probs_np, nan=1e-8, posinf=1-1e-8, neginf=1e-8)
            probs_np = np.clip(probs_np, 1e-12, 1.0 - 1e-12)
            test_probs.extend(probs_np)
            del out, logits, probs_all, probs_t, probs_np
    
    # Create submission using only the ID column from the original file to minimize RAM overhead
    submission_df = pd.read_csv(TEST_DATA_PATH, usecols=['test_id'])
    submission_df['is_duplicate'] = test_probs
    submission_df.to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission successfully saved to {SUBMISSION_PATH}")
