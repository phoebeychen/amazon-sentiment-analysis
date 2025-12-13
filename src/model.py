import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import Trainer

# LSTM Model
class SentimentNet(nn.Module):
    def __init__(
            self,
            vocab_size,
            output_size,
            embedding_dim,
            hidden_dim,
            n_layers,
            drop_prob=0.3,
    ):
        super(SentimentNet, self).__init__()
        self.output_size = output_size
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, n_layers, dropout=drop_prob, batch_first=True
        )
        self.dropout = nn.Dropout(drop_prob)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x):
        x = x.long()

        embeds = self.embedding(x)  # shape: (batch, seq, embedding_dim)

        lstm_out, _ = self.lstm(embeds)

        last_step_out = lstm_out[:, -1, :]  # shape: (batch, hidden_dim)

        out = self.dropout(last_step_out)
        out = self.fc(out)  # shape: (batch, output_size)

        return out



# Transformer Dataset
class AmazonSentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)


# Custom Weighted Trainer
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        weights = self.class_weights.to(logits.device)

        loss_fct = nn.CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))

        return (loss, outputs) if return_outputs else loss