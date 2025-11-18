import sys
import pandas

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
import torch.optim as optim
from transformers import AutoTokenizer

sys.path.insert(1, '../notebooks/')
sys.path.insert(1, 'models/')
import load_data
from dataset import TextualDataset
from text_model import TextualSentimentModel


def test_textual_model():
    batch_size = 32

    loader = load_data.DataLoader(base_path='../data')
    df = loader.load_mvsa_single()

    tokenizer = AutoTokenizer.from_pretrained('roberta-base')

    text_dataset = TextualDataset(df, tokenizer)
    dataset_size = len(text_dataset)
    train_size = int(0.8 * dataset_size)
    validation_size = dataset_size - train_size
    train_data, val_data = random_split(
        text_dataset, [train_size, validation_size])

    # Create DataLoaders
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(
        val_data, batch_size=batch_size, collate_fn=collate)

    num_epochs = 30
    learning_rate = 1e-5
    device='cuda' if torch.cuda.is_available() else 'cpu'

    model = TextualSentimentModel()
    model = nn.DataParallel(model)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(num_epochs):
        print(f"Starting TRAINING for epoch {epoch+1}...")
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            # Send inputs and labels to device
            for key, value in inputs.items():
                inputs[key] = inputs[key].to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        
        # Validation loop
        print(f"Starting VALIDATION for epoch {epoch+1}...")
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                # Send inputs and labels to device
                for key, value in inputs.items():
                    inputs[key] = inputs[key].to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                _, correct_label = torch.max(labels, 1)
                total += labels.size(0)
                correct += (predicted == correct_label).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        print(f"Epoch [{epoch+1}/{num_epochs}] "
                f"Train Loss: {avg_train_loss:.4f} "
                f"Val Loss: {avg_val_loss:.4f} "
                f"Val Acc: {accuracy:.2f}%")

    torch.save(model.state_dict(), "text_model.pt")


def collate(batch):
    """
    Ensures that the batch is formatted correctly including adding necessary padding.
    """
    inputs, labels = list(zip(*batch))

    labels = torch.stack(labels)
    labels = torch.nn.functional.one_hot(labels, num_classes=3).float()

    # Extract input_ids and attention_masks
    input_ids = [x['input_ids'] for x in inputs]
    attention_masks = [x['attention_mask'] for x in inputs]

    # Pad them to the same length
    padded_input_ids = pad_sequence(
        input_ids, batch_first=True, padding_value=0)
    padded_attention_masks = pad_sequence(
        attention_masks, batch_first=True, padding_value=0)

    # Combine into one dict
    batch_padded = {
        'input_ids': padded_input_ids,
        'attention_mask': padded_attention_masks
    }

    return batch_padded, labels

if __name__ == "__main__":
    test_textual_model()