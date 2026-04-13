import argparse
import logging
import pandas as pd
import matplotlib.pyplot as plt

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s - %(levelname)s - %(message)s"
)

def plot_model_learning_curves(ax_loss, ax_acc, model_df, model_name):
    ax_loss.plot(model_df["epoch"], model_df["train_loss"], label="Train")
    ax_loss.plot(model_df["epoch"], model_df["val_loss"], label="Validation")
    ax_loss.set_title(f"Model {model_name} Loss")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(loc="lower left")
    ax_loss.set_xticks(model_df["epoch"])
    ax_loss.set_ylim(0, 0.5)

    ax_acc.plot(model_df["epoch"], model_df["train_accuracy"], label="Train")
    ax_acc.plot(model_df["epoch"], model_df["val_accuracy"], label="Validation")
    ax_acc.set_title(f"Model {model_name} Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend(loc="lower left")
    ax_acc.set_xticks(model_df["epoch"])
    ax_acc.set_ylim(75, 100)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Arguments for visulization of learning curve")
  parser.add_argument("--path_model_a", type=str, help="Path to model A")
  parser.add_argument("--path_model_b", type=str, help="Path to model B")
  parser.add_argument("--path_model_c", type=str, help="Path to model C")
  parser.add_argument("--path_model_d", type=str, help="Path to model D")
  parser.add_argument("--path_output", type=str, help="Path to visualization output")

  args = parser.parse_args()
  path_model_A = args.path_model_a
  path_model_B = args.path_model_b
  path_model_C = args.path_model_c
  path_model_D = args.path_model_d
  output_path = args.path_output

  # Read csv
  lr_model_a = pd.read_csv(path_model_A + "/learning.csv", index_col=0)
  lr_model_b = pd.read_csv(path_model_B + "/learning.csv", index_col=0)
  lr_model_c = pd.read_csv(path_model_C + "/learning.csv", index_col=0)
  lr_model_d = pd.read_csv(path_model_D + "/learning.csv", index_col=0)
  logging.info(f"CSV shape for model A: {lr_model_a.shape}")
  logging.info(f"CSV shape for model B: {lr_model_b.shape}")
  logging.info(f"CSV shape for model C: {lr_model_c.shape}")
  logging.info(f"CSV shape for model D: {lr_model_d.shape}")

  # Plotting
  fig, axes = plt.subplots(2, 4, figsize=(20, 8))
  plot_model_learning_curves(axes[0, 0], axes[1, 0], lr_model_a, "A")
  plot_model_learning_curves(axes[0, 1], axes[1, 1], lr_model_b, "B")
  plot_model_learning_curves(axes[0, 2], axes[1, 2], lr_model_c, "C")
  plot_model_learning_curves(axes[0, 3], axes[1, 3], lr_model_d, "D")
  plt.tight_layout()
  plt.savefig(output_path + "learning_curves.png")
  logging.info(f"Completely saved visualization on {output_path + "learning_curves.png"}")