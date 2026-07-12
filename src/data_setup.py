from torchvision import transforms, datasets
from torch.utils.data import DataLoader
def create_dataloaders(dataset_class, batch_size: int, data_dir:str, transform):
    """
    Create dataloaders for training and testing datasets.

    Args:
        dataset_class (class): The class of the dataset to be used.
        batch_size (int): The batch size for the dataloaders.
        data_dir (str): The directory where the dataset is located.
        transform (callable): The transformation function to be applied to the dataset.

    Returns:
        train_dataloader (DataLoader): The dataloader for the training dataset.
        test_dataloader (DataLoader): The dataloader for the test dataset.
        train_dataset_classes (List[str]): The list of classes present in the training dataset.
    """
    # Create training dataset
    train_dataset = dataset_class(
        root=data_dir,
        download=True,
        train=True,
        transform=transform
    )

    # Create test dataset
    test_dataset = dataset_class(
        root=data_dir,
        download=True,
        train=False,
        transform=transform
    )

    # Create dataloaders
    train_dataloader = DataLoader(dataset=train_dataset, shuffle=True, batch_size=batch_size)
    test_dataloader = DataLoader(dataset=test_dataset, shuffle=False, batch_size=batch_size)

    return train_dataloader, test_dataloader, train_dataset.classes