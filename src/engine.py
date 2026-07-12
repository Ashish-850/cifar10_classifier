import torch
from torchmetrics import Accuracy
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from src.utils import set_seed, get_device

# trainning loop
def train_step(model:torch.nn.Module,
               data_loader: DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn: Accuracy, 
               device: torch.device):
  train_loss = 0
  model.train()
  accuracy_fn.reset()
  for batch, (X, y) in enumerate(data_loader):
    X, y = X.to(device), y.to(device) 
    y_logits = model(X) # forward pass
    loss = loss_fn(y_logits, y) # calculate the loss
    train_loss += loss.item() # update loss
    accuracy_fn.update(y_logits, y) # update accuracy
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  train_loss /= len(data_loader)
  train_acc = accuracy_fn.compute()
  return train_loss, train_acc

# testing loop
def test_step(model:torch.nn.Module,
              data_loader: DataLoader,
              loss_fn: torch.nn.Module,
              accuracy_fn: Accuracy,
              device: torch.device):
  test_loss = 0
  model.eval()
  accuracy_fn.reset()
  with torch.inference_mode():
    for batch, (X,y) in enumerate(data_loader):
      X, y = X.to(device), y.to(device)
      y_logits = model(X)
      loss = loss_fn(y_logits, y)
      test_loss += loss.item()
      accuracy_fn.update(y_logits, y)
  test_loss /= len(data_loader)
  test_acc = accuracy_fn.compute()  
  return test_loss, test_acc

# trainning model
def train_model(model_class: type[torch.nn.Module],
                input_shape: int,
                hidden_units: int,
                epochs:int,
                learning_rate:float,
                train_dataloader: DataLoader,
                test_dataloader: DataLoader,
                loss_fn_class: type[torch.nn.Module],
                optimizer_class: type[torch.optim.Optimizer]
                ):
  set_seed()
  device = get_device()
  print(f"Trainning on {device}\n")
  output_shape = len(train_dataloader.dataset.classes) # type: ignore
  model = model_class(input_shape=input_shape, hidden_units=hidden_units, output_shape=output_shape).to(device)
  loss_fn = loss_fn_class()
  optimizer = optimizer_class(params=model.parameters(), lr=learning_rate) # type: ignore
  accuracy_fn = Accuracy(task="multiclass", num_classes=output_shape).to(device)
  results = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }
  
  pbar = tqdm(range(epochs), desc="Training...")
  for epoch in pbar:
    train_loss, train_acc = train_step(model=model, 
                                       data_loader=train_dataloader, 
                                       loss_fn=loss_fn, 
                                       optimizer=optimizer, 
                                       accuracy_fn=accuracy_fn, 
                                       device=device) 
    test_loss, test_acc = test_step(model=model, 
                                    data_loader=test_dataloader, 
                                    loss_fn=loss_fn,
                                    accuracy_fn=accuracy_fn,
                                    device=device) 
    results["train_loss"].append(train_loss)
    results["test_loss"].append(test_loss)
    results["train_acc"].append(train_acc.item()) 
    results["test_acc"].append(test_acc.item())
    pbar.set_description(f"Epoch: {epoch+1}/{epochs}\n")
    pbar.set_postfix(
       train_loss=f"{train_loss:.4f}",
            train_acc=f"{train_acc * 100:.2f}%", 
            test_loss=f"{test_loss:.4f}",
            test_acc=f"{test_acc * 100:.2f}%"
    )

  return {
       "model": model,
       "model_name": model.__class__.__name__,
       "results": results,
       "optimizer": optimizer.__class__.__name__,
       "learning_rate": learning_rate,
       "epochs": epochs,
    }

