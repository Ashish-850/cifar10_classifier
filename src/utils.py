import torch
import matplotlib.pyplot  as plt
from pathlib import Path
import pandas as pd
import random
from torch.utils.data import DataLoader
from torchmetrics import ConfusionMatrix
from sklearn.metrics import ConfusionMatrixDisplay

def get_device():
  if torch.cuda.is_available():
    return torch.device("cuda")
  if torch.mps.is_available():
    return "mps"
  else:
    return "cpu"
  
def set_seed(seed:int =42):
  torch.manual_seed(seed)
  device = get_device()
  if device == "cuda":
    torch.cuda.manual_seed(seed)
  if device == "mps":
    torch.mps.manual_seed(seed)

def plot_loss_curves(results, save_path: str | Path | None = None):
  train_loss = results["train_loss"]
  train_acc = results["train_acc"]
  test_loss = results["test_loss"]
  test_acc = results["test_acc"]
  epochs = range(len(test_loss))
  fig, axs = plt.subplots(1,2, figsize=(10, 5) , layout="constrained")
  # Loss
  axs[0].plot(epochs, train_loss, label="Train Loss")
  axs[0].plot(epochs, test_loss, label="Test Loss")
  axs[0].set_title("Loss vs Epochs")
  axs[0].set_xlabel("Epochs")
  axs[0].set_ylabel("Loss")
  axs[0].legend()

  # Accuracy
  axs[1].plot(epochs, train_acc, label="Train Accuracy")
  axs[1].plot(epochs, test_acc, label="Test Accuracy")
  axs[1].set_title("Accuracy vs Epochs")
  axs[1].set_xlabel("Epochs")
  axs[1].set_ylabel("Accuracy")
  axs[1].legend()
  if save_path:
    save_plot(save_path=save_path)
  plt.show()


def save_model(model: torch.nn.Module, model_name:str)-> None:
  if not model_name.endswith(".pth"):
    raise ValueError("Model name must ends with '.pth'")
  path = Path("../models")
  path.mkdir(parents=True, exist_ok=True)
  model_save_path = path/model_name
  torch.save(model.state_dict(), model_save_path)

def load_model(model: torch.nn.Module, model_name: str):
  path = Path("../models")
  model_load_path = path/model_name
  model.load_state_dict(torch.load(model_load_path))
  model.eval()
  return model


def save_experiment(
    experiment_name,
    model_name,
    hidden_units,
    conv_blocks,
    optimizer,
    learning_rate,
    batch_size,
    epochs,
    results,
):
    experiment = {
        "Experiment": experiment_name,
        "Model": model_name,
        "Hidden Units": hidden_units,
        "Conv Blocks": conv_blocks,
        "Optimizer": optimizer,
        "Learning Rate": learning_rate,
        "Batch Size": batch_size,
        "Epochs": epochs,
        "Train Accuracy": results["train_acc"][-1],
        "Test Accuracy": results["test_acc"][-1],
        "Train Loss": results["train_loss"][-1],
        "Test Loss": results["test_loss"][-1],
    }

    csv_path = Path("../experiments/experiments.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([experiment])

    if csv_path.exists():
        df.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        df.to_csv(csv_path, index=False)

    print(f"Experiment saved to {csv_path}")

def prediction(model: torch.nn.Module, 
               image: torch.Tensor):
  if image.dim() == 3:
    image = image.unsqueeze(0)
  model.eval()
  device = next(model.parameters()).device
  with torch.inference_mode():
    logits = model(image.to(device))
    return logits.argmax(dim=1).item()
  
def save_plot(save_path: str | Path, dpi: int = 300):
  save_path = Path(save_path)
  save_path.parent.mkdir(parents=True, exist_ok=True)
  plt.savefig(save_path, dpi=dpi, bbox_inches="tight")

    
def predicted_img_mat(rows:int, cols:int, data_loader:DataLoader, model:torch.nn.Module, save_path: str | Path | None = None):
  class_names = data_loader.dataset.classes
  fig, axs = plt.subplots(nrows=rows, ncols=cols, figsize=(cols * 3, rows * 3))
  for row in range(rows):
    for col in range(cols):
      image, label = data_loader.dataset[random.randrange(len(data_loader.dataset))]
      pred = prediction(model=model, image=image)
      color = "green" if pred == label else "red"
      axs[row][col].imshow(image.permute(1,2,0), cmap="RdYlBu")
      axs[row][col].set_title(f"Prediction: {class_names[pred]} \n True: {class_names[label]}", color=color, fontsize=8)
      axs[row][col].axis("off")
  if save_path:
    save_plot(save_path=save_path)

def get_prediction(model: torch.nn.Module, dataloader: DataLoader):
  all_pred = []
  all_true = []
  model.eval()
  device = next(model.parameters()).device
  with torch.inference_mode():
    for X, y in dataloader:
      X, y = X.to(device), y.to(device)
      y_logits = model(X)
      y_pred = y_logits.argmax(dim=1)
      all_pred.extend(y_pred.cpu())
      all_true.extend(y.cpu())

  return all_pred, all_true

def confusion_matrix(model: torch.nn.Module, data_loader: DataLoader, task: str = "multiclass", save_path: str | Path | None = None):
  class_names = data_loader.dataset.classes
  y_pred, y_true = get_prediction(model=model, dataloader=data_loader)
  confmat = ConfusionMatrix(task=task, num_classes=len(class_names))
  cm = confmat(torch.tensor(y_pred), torch.tensor(y_true)).cpu().numpy()
  fig, ax = plt.subplots(figsize=(12, 10))
  ConfusionMatrixDisplay(
      confusion_matrix=cm,
      display_labels=class_names
  ).plot(
      ax=ax,
      cmap="Blues",
      xticks_rotation=45,
      values_format="d",
      colorbar=True

  )
  plt.title(f"{model.__class__.__name__} Confusion Matrix", fontsize=16, fontweight="bold")
  plt.tight_layout()
  if save_path:
    save_plot(save_path=save_path)
  
  plt.show()