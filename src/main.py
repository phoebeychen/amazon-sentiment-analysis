import torch
import numpy as np
import argparse
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

# transformer imports
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments

# local imports
from utils import load_and_preprocess_data, build_vocab, encode_and_pad, compute_metrics
from model import SentimentNet, AmazonSentimentDataset, WeightedTrainer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Settings
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
DATA_PATHS = [
    "data/1429_1.csv",
    "data/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv",
    "data/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv"
]

# LSTM Hyperparameters
LSTM_EMBEDDING_DIM = 400
LSTM_HIDDEN_DIM = 128
LSTM_N_LAYERS = 2
LSTM_BATCH_SIZE = 100
LSTM_LR = 0.005
LSTM_EPOCHS = 5
LSTM_CLIP = 5


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Data
    print("Loading and cleaning data...")
    try:
        data = load_and_preprocess_data(DATA_PATHS)
    except FileNotFoundError:
        print("Error: Data files not found in data/ folder. Please download them.")
        return


    # ==========================================
    DEBUG_MODE = False
    if DEBUG_MODE:
        print("\n" + "=" * 40)
        print("⚠️  DEBUG MODE IS ON")
        print("    Only using random 1000 samples to test pipeline.")
        print("    Training results will be meaningless!")
        print("=" * 40 + "\n")
        if len(data) > 1000:
            data = data.sample(n=1000, random_state=42)
        else:
            data = data
    # ==========================================

    # 2. Split Data
    X = data['cleaned_text'].tolist()
    y = data['label'].tolist()

    # Stratified split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    # Calculate Class Weights
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float)
    pos_weight = torch.tensor([class_weights[1] / class_weights[0]], dtype=torch.float32).to(device)

    final_results = {}

    # ===================== LSTM =======================================

    # 1. build vocab
    word2idx = build_vocab(X_train, min_freq=1)
    vocab_size = len(word2idx) + 1

    # 2. encode
    train_features = encode_and_pad(X_train, word2idx, MAX_LENGTH)
    val_features = encode_and_pad(X_val, word2idx, MAX_LENGTH)
    test_features = encode_and_pad(X_test, word2idx, MAX_LENGTH)

    # 3. dataloaders
    train_data_lstm = TensorDataset(torch.from_numpy(train_features), torch.tensor(y_train))
    val_data_lstm = TensorDataset(torch.from_numpy(val_features), torch.tensor(y_val))
    test_data_lstm = TensorDataset(torch.from_numpy(test_features), torch.tensor(y_test))

    # Drop last to avoid errors with batch normalization or size mismatch in small batches
    train_loader = DataLoader(train_data_lstm, shuffle=True, batch_size=LSTM_BATCH_SIZE,
                              drop_last=True if len(train_features) > LSTM_BATCH_SIZE else False)
    val_loader = DataLoader(val_data_lstm, shuffle=True, batch_size=LSTM_BATCH_SIZE, drop_last=False)
    test_loader = DataLoader(test_data_lstm, shuffle=True, batch_size=LSTM_BATCH_SIZE, drop_last=False)

    # 4. LSTM Model Setup
    lstm_model = SentimentNet(vocab_size, output_size=1, embedding_dim=LSTM_EMBEDDING_DIM,
                              hidden_dim=LSTM_HIDDEN_DIM, n_layers=LSTM_N_LAYERS)
    lstm_model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=LSTM_LR)

    # 5. training model
    valid_loss_min = np.inf
    # Handle edge case for DEBUG mode where data < batch size
    if len(train_loader) == 0:
        print("Warning: Data size too small for LSTM Batch Size. Skipping LSTM Training in DEBUG mode.")
        final_results['LSTM'] = {'Accuracy': 0.0, 'F1-Macro': 0.0}
    else:
        for epoch in range(LSTM_EPOCHS):
            lstm_model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                lstm_model.zero_grad()
                output = lstm_model(inputs)
                loss = criterion(output.squeeze(), labels.float())
                loss.backward()
                nn.utils.clip_grad_norm_(lstm_model.parameters(), LSTM_CLIP)
                optimizer.step()

            # Validation
            val_losses = []
            lstm_model.eval()
            with torch.no_grad():
                for inp, lab in val_loader:
                    inp, lab = inp.to(device), lab.to(device)
                    out = lstm_model(inp)
                    val_loss = criterion(out.squeeze(), lab.float())
                    val_losses.append(val_loss.item())

            mean_val_loss = np.mean(val_losses) if val_losses else 0
            print(f"LSTM Epoch: {epoch + 1}/{LSTM_EPOCHS} | Val Loss: {mean_val_loss:.4f}")

            if mean_val_loss <= valid_loss_min:
                torch.save(lstm_model.state_dict(), "./checkpoints/lstm_best.pt")
                valid_loss_min = mean_val_loss
        # 6. Evaluation
        print("Evaluating LSTM on Test Set...")
        if os.path.exists("./checkpoints/lstm_best.pt"):
            lstm_model.load_state_dict(torch.load("./checkpoints/lstm_best.pt"))

        lstm_model.eval()
        test_preds = []
        test_labels = []
        with torch.no_grad():
            for inp, lab in test_loader:
                inp, lab = inp.to(device), lab.to(device)
                out = lstm_model(inp)
                probs = torch.sigmoid(out.squeeze())
                preds = torch.round(probs)
                test_preds.extend(preds.cpu().numpy())
                test_labels.extend(lab.cpu().numpy())

        lstm_acc = accuracy_score(test_labels, test_preds)
        lstm_f1 = f1_score(test_labels, test_preds, average='macro')
        final_results['LSTM'] = {'Accuracy': lstm_acc, 'F1-Macro': lstm_f1}
        print(f"LSTM Results -> Accuracy: {lstm_acc:.4f}, F1-Macro: {lstm_f1:.4f}")

        # Save LSTM Model
        lstm_save_dir = "./models/final_lstm_model"
        os.makedirs(lstm_save_dir, exist_ok=True)

        # save weights
        if os.path.exists("./checkpoints/lstm_best.pt"):
            best_state = torch.load("./checkpoints/lstm_best.pt")
            torch.save(best_state, os.path.join(lstm_save_dir, "model.pt"))
        else:
            torch.save(lstm_model.state_dict(), os.path.join(lstm_save_dir, "model.pt"))

        # save word2idx
        with open(os.path.join(lstm_save_dir, "vocab.json"), "w") as f:
            json.dump(word2idx, f)

        # save config
        lstm_config = {
            "vocab_size": vocab_size,
            "embedding_dim": LSTM_EMBEDDING_DIM,
            "hidden_dim": LSTM_HIDDEN_DIM,
            "n_layers": LSTM_N_LAYERS,
            "output_size": 1
        }
        with open(os.path.join(lstm_save_dir, "config.json"), "w") as f:
            json.dump(lstm_config, f)

    # ===================== Transformer =======================================
    # 1. Tokenization
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_data(texts):
        return tokenizer(texts, max_length=MAX_LENGTH, padding='max_length', truncation=True, return_tensors='pt')

    train_encodings = tokenize_data(X_train)
    val_encodings = tokenize_data(X_val)
    test_encodings = tokenize_data(X_test)

    # 2. Create Datasets
    train_dataset_trans = AmazonSentimentDataset(train_encodings, torch.tensor(y_train))
    val_dataset_trans = AmazonSentimentDataset(val_encodings, torch.tensor(y_val))
    test_dataset_trans = AmazonSentimentDataset(test_encodings, torch.tensor(y_test))


    # 3. Initialize Model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir='./checkpoints',
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_dir='./logs',
    )

    # 5. Train
    trainer = WeightedTrainer(
        class_weights=weights_tensor,
        model=model,
        args=training_args,
        train_dataset=train_dataset_trans,
        eval_dataset=val_dataset_trans,
        compute_metrics=compute_metrics
    )

    print("Starting training...")
    trainer.train()

    # 6. Evaluate
    print("Evaluating Transformer on Test Set...")
    trans_results = trainer.evaluate(test_dataset_trans)

    final_results['Transformer'] = {
        'Accuracy': trans_results['eval_accuracy'],
        'F1-Macro': trans_results['eval_f1_macro']
    }

    # Save final model
    save_path = "./models/final_transformer_model"
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)

    print("Model saved to ./models/final_transformer_model")

    # ====================================== Final model comparison ======================================
    print("\n" + "=" * 50)
    print(">>> FINAL MODEL COMPARISON <<<")
    print("=" * 50)
    print(f"{'Model':<15} | {'Accuracy':<10} | {'F1-Macro':<10}")
    print("-" * 40)
    for model_name, metrics in final_results.items():
        print(f"{model_name:<15} | {metrics['Accuracy']:.4f}     | {metrics['F1-Macro']:.4f}")
    print("-" * 40)

if __name__ == "__main__":
    main()
