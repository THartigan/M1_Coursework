import numpy as np
from sklearn.model_selection import train_test_split
import torchvision
from torchvision import transforms
from torch.utils.data import ConcatDataset, Sampler, Dataset
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from pathlib import Path
from typing import Optional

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

    elif name == "synthetic_binary":
        X, y = construct_binary_synthetic_dataset(num_samples_per_class=1000, random_seed=42)
        Xtr, ytr, Xval, yval = produce_val_set(X, y, val_size=val_size)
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
    elif name == "synthetic_binary":
        Xtest, ytest = construct_binary_synthetic_dataset(num_samples_per_class=500, random_seed=123)
        return Xtest, ytest
    else:
        raise ValueError(f"Unknown dataset name: {name}")

def construct_binary_synthetic_dataset(num_samples_per_class: int =100, random_seed: int =42) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct a simple synthetic binary classification dataset.
    Args:
    -----
        num_samples_per_class (int): Number of samples per class.
        random_seed (int): Random seed for reproducibility.
    Returns:
    --------
        X (np.ndarray): Generated features of shape (2*num_samples_per_class, 2).
        y (np.ndarray): Generated labels of shape (2*num_samples_per_class,).
    """
    np.random.seed(random_seed)
    class_0 = np.random.normal(loc=0.0, scale=1.0, size=(num_samples_per_class, 2))
    class_1 = np.random.normal(loc=5.0, scale=1.0, size=(num_samples_per_class, 2))
    X = np.vstack((class_0, class_1))
    y = np.array([0]*num_samples_per_class + [1]*num_samples_per_class)
    return X, y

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
                  weighted_sampler: bool = False, num_workers: int = 0, seed: int = 42) -> DataLoader:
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
    return loaders[0] if len(loaders) == 1 else loaders

def build_triplet_loader(*datasets,
                         batch_size: int = 64,
                         classes_per_batch: int = 4,
                         num_workers: int = 0,
                         seed: int = 42,
                         drop_last: bool = True) -> list[DataLoader]:
    """
    Build PyTorch DataLoaders with balanced per-batch class sampling that yield
    (anchor, positive, negative, label) tensors ready for triplet loss.
    Args:
    -----
        *datasets: Variable number of datasets, each as a tuple (X, y), where \
            both X and y are numpy arrays.
        batch_size (int): Batch size for the DataLoader.
        classes_per_batch (int): Number of distinct classes to include in each batch.
        num_workers (int): Number of worker threads for data loading.
        seed (int): Random seed for reproducibility.
        drop_last (bool): Whether to drop the last incomplete batch.
    Returns:
    --------
        loaders (list | DataLoader): DataLoader if one dataset, else list of DataLoaders.
    """
    loaders = []
    for X, y in datasets:
        if batch_size % classes_per_batch != 0:
            raise ValueError("batch_size must be divisible by classes_per_batch for balanced sampling.")
        num_samples_per_class = batch_size // classes_per_batch
        if num_samples_per_class < 2:
            raise ValueError("Need at least 2 samples per class in a batch to form anchor/positive pairs.")

        tensor_x = torch.tensor(X, dtype=torch.float32)
        tensor_y = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(tensor_x, tensor_y)

        base_rng = torch.Generator().manual_seed(seed)

        sampler = TripletBatchSampler(labels=y,
                                      num_classes=classes_per_batch,
                                      num_samples_per_class=num_samples_per_class,
                                      drop_last=drop_last,
                                      generator=base_rng)

        loader = DataLoader(dataset,
                            batch_sampler=sampler,
                            num_workers=num_workers,
                            collate_fn=_triplet_collate_fn,
                            generator=base_rng)
        loaders.append(loader)
    return loaders[0] if len(loaders) == 1 else loaders

class TripletBatchSampler(Sampler):
    """
    Custom Sampler to yield batches of triplets (anchor, positive, negative)
    for triplet loss training.
    """
    def __init__(self, labels: np.ndarray, num_classes: int, num_samples_per_class: int,
                 drop_last: bool = True, generator: Optional[torch.Generator] = None):
        self.labels = list(labels)
        self.num_classes = num_classes
        self.num_samples_per_class = num_samples_per_class
        self.drop_last = drop_last
        self.generator = generator
        self.label_to_indices = {}

        for idx, label in enumerate(self.labels):
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)
        self.unique_labels = list(self.label_to_indices.keys())

        batch_size = self.num_classes * self.num_samples_per_class
        self.num_batches = len(self.labels) // (self.num_classes * self.num_samples_per_class) if drop_last \
            else int(np.ceil(len(self.labels) / (batch_size)))

        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2 for triplet sampling.")

    def __iter__(self):
        # Use provided torch.Generator for reproducibility; otherwise fall back to fresh randomness
        rng = torch.Generator()
        if self.generator is not None:
            # advance the shared generator to derive a fresh seed each epoch/iteration
            seed_tensor = torch.randint(0, 2**31, (1,), generator=self.generator)
            rng.manual_seed(int(seed_tensor.item()))

        # Shuffle the per-class indices
        pc_indxs = {}
        for lbl, inds in self.label_to_indices.items():
            inds_tensor = torch.tensor(inds, dtype=torch.long)
            perm = torch.randperm(len(inds_tensor), generator=rng)
            pc_indxs[lbl] = inds_tensor[perm]

        if len(self.unique_labels) < self.num_classes:
            raise ValueError("Not enough unique classes to sample from.")

        for _ in range(self.num_batches):
            # Select classes without replacement
            label_tensor = torch.tensor(self.unique_labels, dtype=torch.long)
            label_perm = torch.randperm(len(label_tensor), generator=rng)
            selected_labels = label_tensor[label_perm[:self.num_classes]].tolist()
            batch_indices = []

            for lbl in selected_labels:
                indices = pc_indxs[lbl]
                # If we run out of indices for this label then resample
                if len(indices) < self.num_samples_per_class:
                    full_indices = torch.tensor(self.label_to_indices[lbl], dtype=torch.long)
                    perm = torch.randperm(len(full_indices), generator=rng)
                    indices = full_indices[perm]
                    pc_indxs[lbl] = indices
                batch_indices.extend(indices[:self.num_samples_per_class].tolist())
                # Remove used indices
                pc_indxs[lbl] = indices[self.num_samples_per_class:]
            yield batch_indices

    def __len__(self):
        return self.num_batches

class TripletDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.by_class = {c.item(): (self.y == c).nonzero().squeeze(1) for c in self.y.unique()}
        self.classes = list(self.by_class.keys())

    def __getitem__(self, idx):
        anchor = self.X[idx]
        ay = self.y[idx].item()
        p_idx = int(np.random.choice(self.by_class[ay]))
        neg_class = np.random.choice([c for c in self.classes if c != ay])
        n_idx = int(np.random.choice(self.by_class[neg_class]))
        return anchor, self.X[p_idx], self.X[n_idx], ay

    def __len__(self):
        return len(self.X)


def _triplet_collate_fn(batch):
    """
    Collate function to turn a batch of (x, y) pairs into triplets plus labels.
    Assumes each batch has at least two samples per class and at least two classes.
    """
    # When using a batch sampler, `batch` arrives as a tuple of batched tensors.
    if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], torch.Tensor):
        xs, ys_tensor = batch
    else:
        xs, ys = zip(*batch)
        xs = torch.stack(xs)
        ys_tensor = torch.stack(ys).view(-1)

    anchor_list = []
    positive_list = []
    negative_list = []
    label_list = []

    for i, (x_anchor, y_anchor) in enumerate(zip(xs, ys_tensor)):
        same_class_indices = (ys_tensor == y_anchor).nonzero(as_tuple=False).view(-1)
        same_class_indices = same_class_indices[same_class_indices != i]
        if len(same_class_indices) == 0:
            raise ValueError("Batch does not contain at least two samples for class "
                             f"{y_anchor.item()}; increase batch_size or adjust sampling.")
        pos_idx = same_class_indices[torch.randint(len(same_class_indices), (1,)).item()]

        diff_class_indices = (ys_tensor != y_anchor).nonzero(as_tuple=False).view(-1)
        if len(diff_class_indices) == 0:
            raise ValueError("Batch does not contain a different class; increase classes_per_batch.")
        neg_idx = diff_class_indices[torch.randint(len(diff_class_indices), (1,)).item()]

        anchor_list.append(x_anchor)
        positive_list.append(xs[pos_idx])
        negative_list.append(xs[neg_idx])
        label_list.append(y_anchor)

    return (torch.stack(anchor_list),
            torch.stack(positive_list),
            torch.stack(negative_list),
            torch.stack(label_list))
