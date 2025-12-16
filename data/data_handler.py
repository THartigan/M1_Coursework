import numpy as np
from sklearn.model_selection import train_test_split
import torchvision
from torchvision import transforms
from torch.utils.data import ConcatDataset
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
def load_train_dataset(name: str = "local", val_size: float = 0.2) -> tuple[np.ndarray,
    np.ndarray, np.ndarray, np.ndarray]:
    """
    Load training dataset based on the given name.

    Args:
    -----
        name (str): Name of the dataset to load - "local", "MNSIST", "CIFAR10".

    Returns:
    --------
        Xtr (np.ndarray): Training images.
        ytr (np.ndarray): Training labels.
        Xval (np.ndarray): Validation images.
        yval (np.ndarray): Validation labels.
    """
    if name == "local":
        dtr = np.load(ROOT_DIR / 'handwritten-dataset-tjh200-train.npz')
        Xtr, ytr = dtr['images'], dtr['label']
        Xtr, ytr, Xval, yval = produce_val_set(Xtr, ytr, val_size=val_size)
        return Xtr, ytr, Xval, yval

    elif name == "MNSIST":
        raise NotImplementedError("MNSIST dataset should only be used for testing, " \
        "so training loading is not implemented.")

    elif name == "CIFAR10":
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        trainset = torchvision.datasets.CIFAR10(root='./datasets', train=True,
                                                download=True, transform=transform)
        # Reshape data to (H, W, C)
        Xtr = np.array([np.transpose(np.array(img), (1, 2, 0)) for img, _ in trainset])
        ytr = np.array([label for _, label in trainset])
        Xtr, ytr, Xval, yval = produce_val_set(Xtr, ytr, val_size=val_size)
        return Xtr, ytr, Xval, yval

    else:
        raise ValueError(f"Unknown dataset name: {name}")

def load_test_dataset(name: str = "local") -> tuple[np.ndarray, np.ndarray]:
    """
    Load test dataset based on the given name.

    Parameters:
    -----
        name (str): Name of the dataset to load - "local", "MNIST", "CIFAR10".

    Returns:
    --------
        Xtest (np.ndarray): Test images.
        ytest (np.ndarray): Test labels.
    """

    if name == "local":
        dtest = np.load(ROOT_DIR / 'handwritten-dataset-tjh200-test.npz')
        Xtest, ytest = dtest['images'], dtest['label']
        return Xtest, ytest

    elif name == "MNIST":
        # Load the whole MNIST dataset, combining train and test sets
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        mnist_train = torchvision.datasets.MNIST(root='./datasets', train=True,
                                                download=True, transform=transform)
        mnist_test = torchvision.datasets.MNIST(root='./datasets', train=False,
                                               download=True, transform=transform)
        mnist_full = ConcatDataset([mnist_train, mnist_test])

        # Reshape data to (H, W, C)
        Xtest = np.array([np.transpose(np.array(img), (1, 2, 0)) for img, _
                          in mnist_full]) # type: ignore
        ytest = np.array([label for _, label in mnist_full]) # type: ignore
        return Xtest, ytest

    elif name == "CIFAR10":
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        testset = torchvision.datasets.CIFAR10(root='./datasets', train=False,
                                               download=True, transform=transform)
        # Reshape data to (H, W, C)
        Xtest = np.array([np.transpose(np.array(img), (1, 2, 0)) for img, _ in testset])
        ytest = np.array([label for _, label in testset])
        return Xtest, ytest
    else:
        raise ValueError(f"Unknown dataset name: {name}")

def produce_val_set(Xtr, ytr, val_size=0.2, random_state=42):
    """
    Split the training data into training and validation sets.
    Args:
    -----
        Xtr (np.ndarray): Training images.
        ytr (np.ndarray): Training labels.
        val_size (float): Proportion of the training data to use as validation set.
        random_state (int): Random seed for reproducibility.
    Returns:
    --------
        X_train (np.ndarray): Training images after split.
        y_train (np.ndarray): Training labels after split.
        X_val (np.ndarray): Validation images.
        y_val (np.ndarray): Validation labels.
    """

    X_train, X_val, y_train, y_val = train_test_split(Xtr,
                                                      ytr,
                                                      test_size=val_size,
                                                      random_state=random_state,
                                                      stratify=ytr)
    return X_train, y_train, X_val, y_val

def build_loaders(*datasets, batch_size: int = 64, shuffle: bool = True,
                  weighted_sampler: bool = False, num_workers: int = 0, seed: int = 42) -> list[DataLoader]:
    """
    Build PyTorch DataLoaders for the given datasets.
    Args:
    -----
        *datasets: Variable number of datasets, each as a tuple (X, y), where \
            both X and y are numpy arrays.
        batch_size (int): Batch size for the DataLoader.
        shuffle (bool): Whether to shuffle the data.
    Returns:
    --------
        loaders (list): List of DataLoaders corresponding to the input datasets.
    """
    if weighted_sampler and shuffle:
        raise ValueError("Cannot use weighted_sampler and shuffle at the same time.")

    loaders = []
    for X, y in datasets:
        tensor_x = torch.tensor(X, dtype=torch.float32)
        tensor_y = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(tensor_x, tensor_y)
        if weighted_sampler:
            class_sample_count = np.bincount(y)
            class_weights = 1.0 / np.clip(class_sample_count, a_min=1, a_max=None)
            sample_weights = class_weights[y]
            samples_weight = torch.from_numpy(sample_weights).double()
            sampler = WeightedRandomSampler(samples_weight, len(samples_weight), # type: ignore
                                            replacement=True,
                                            generator=torch.Generator().manual_seed(seed))
            loader = DataLoader(dataset,
                                batch_size=batch_size,
                                shuffle=shuffle,
                                sampler=sampler if weighted_sampler else None,
                                num_workers=num_workers,
                                generator=torch.Generator().manual_seed(seed))
        else:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                generator=torch.Generator().manual_seed(seed))
        loaders.append(loader)
    return loaders
