import argparse
import logging
import yaml
import pandas as pd
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from data import CustomDataset
from model import Classifier

logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(levelname)s - %(message)s'
)


def evaluate_model(model, data_loader, criterion, device):
  model.eval()
  total_loss = 0
  correct_predictions = 0
  total_samples = 0
  with torch.no_grad():
    for tokens, masks, labels in data_loader:
      tokens, masks, labels = tokens.to(device), masks.to(device), labels.to(device)
      logits = model(tokens, masks)
      loss = criterion(logits, labels)
      total_loss += loss.item()
      _, predicted = torch.max(logits.data, 1)
      total_samples += labels.size(0)
      correct_predictions += (predicted == labels).sum().item()
  avg_loss = total_loss / len(data_loader)
  accuracy = 100 * correct_predictions / total_samples
  return avg_loss, accuracy


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Arguments for training")
  parser.add_argument("--config_path", type=str, help="YAML configuration")

  args = parser.parse_args()
  config_path = args.config_path

  # Read YAML configuration
  with open(config_path, "r") as f:
      config = yaml.safe_load(f)
  seed = config["seed"]
  data_path = config["path"]["data_path"]
  output_path = config["path"]["output_path"]
  batch_size = config["data"]["batch_size"]
  vocab_size = config["data"]["vocab_size"]
  seq_length = config["data"]["seq_length"]
  embedding_dim = config["model"]["embedding_dim"]
  num_heads = config["model"]["num_heads"]
  pos_encode = config["model"]["pos_encode"]
  lr = config["model"]["lr"]
  epoch = config["model"]["epoch"]

  # Set seed
  torch.manual_seed(seed)

  # Data module
  train_path = data_path + "/train.csv"
  val_path = data_path + "/validation.csv"
  test_path = data_path + "/test.csv"
  train_dataset = CustomDataset(csv_path=train_path)
  val_dataset = CustomDataset(csv_path=val_path)
  test_dataset = CustomDataset(csv_path=test_path)
  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
  test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
  logging.info(f"Train set size: {len(train_dataset)}")
  logging.info(f"Val set size: {len(val_dataset)}")
  logging.info(f"Test set size: {len(test_dataset)}")

  # Model
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model = Classifier(vocab_size = vocab_size,
                    embedding_dim = embedding_dim,
                    num_heads = num_heads,
                    seq_length = seq_length,
                    num_classes = 2,
                    pos_encode = pos_encode).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr = lr)
  loss_func = nn.CrossEntropyLoss()
  params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
  logging.info(f"Model with positional encoding: {pos_encode}, no. of heads: {num_heads}")
  logging.info(f"Total number of trainable model parameters: {params_trainable}")

  # Training
  train_losses = []
  val_losses = []
  train_accuracies = []
  val_accuracies = []

  logging.info("Training ....")
  start_time = time.time()
  for e in range(epoch):
    model.train()
    total_train_loss = 0
    correct_train = 0
    total_train_samples = 0

    for tokens, masks, labels in train_loader:
      tokens, masks, labels = tokens.to(device), masks.to(device), labels.to(device)
      optimizer.zero_grad()
      logits = model(tokens, masks)
      loss = loss_func(logits, labels)

      # Backward
      loss.backward()
      optimizer.step()
      total_train_loss += loss.item()

      # Calculate accuracy
      _, predicted = torch.max(logits.data, 1)
      total_train_samples += labels.size(0)
      correct_train += (predicted == labels).sum().item()

    avg_train_loss = total_train_loss / len(train_loader)
    train_accuracy = 100 * correct_train / total_train_samples
    train_losses.append(avg_train_loss)
    train_accuracies.append(train_accuracy)

    # Validation
    avg_val_loss, val_accuracy = evaluate_model(model, val_loader, loss_func, device)
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_accuracy)
    logging.info(f"Epoch {e+1} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")
  end_time = time.time() 
  training_time = end_time - start_time
  logging.info(f"Training Time: {training_time:.2f} seconds")

  # Evaluation model
  logging.info(f"Testing ....")
  avg_test_loss, test_accuracy = evaluate_model(model, test_loader, loss_func, device)
  logging.info(f"Test Loss: {avg_test_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%")

  # Export training results
  torch.save(model, output_path + "/model.pth")
  learning_df = pd.DataFrame({
    "epoch": range(1, len(train_losses) + 1),
    "train_loss": train_losses,
    "val_loss": val_losses,
    "train_accuracy": train_accuracies,
    "val_accuracy": val_accuracies
  })
  learning_df.to_csv(output_path + "/learning.csv")
  results_path = output_path + "/results.txt"
  with open(results_path, 'w') as f:
    f.write(f"Model with positional encoding: {pos_encode}, no. of heads: {num_heads}\n")
    f.write(f"Total number of trainable model parameters: {params_trainable}\n")
    f.write(f"Training time: {training_time}\n")
    f.write(f"Test loss: {avg_test_loss:.4f}\n")
    f.write(f"Test accuracy: {test_accuracy:.2f}%\n")
  logging.info("Completed save model and training results")