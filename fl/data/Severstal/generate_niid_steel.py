# 1405-05-07

import numpy as np
import pandas as pd
import random
import json
import os
import argparse
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
from tqdm import trange
import csv

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def read_labels(csv_file, multi_defect="drop"):
    """Returns {image id: class id (0..3)}.
    An image with several defect classes appears in several rows of train.csv:
      multi_defect = "drop"  -> such images are left out (clean single-label classification, default)
      multi_defect = "first" -> the first listed class is used."""
    per_image = {}
    with open(csv_file, newline='') as f:
        for row in csv.DictReader(f):
            per_image.setdefault(row['ImageId'], []).append(int(row['ClassId']) - 1)
    out = {}
    for img, classes in per_image.items():
        classes = sorted(set(classes))
        if len(classes) == 1 or multi_defect == "first":
            out[img] = classes[0]
    return out


def split_images(labels, test_ratio=0.2, seed=0):
    """Train / test split BY IMAGE, stratified by class, done BEFORE anything else, so that no test image
    can appear in the training data of any client."""
    rng = random.Random(seed)
    train_ids, test_ids = [], []
    for c in sorted(set(labels.values())):
        ids = sorted(i for i, l in labels.items() if l == c)
        rng.shuffle(ids)
        n_test = max(1, int(round(test_ratio * len(ids))))
        test_ids += ids[:n_test]
        train_ids += ids[n_test:]
    assert not set(train_ids) & set(test_ids)
    return train_ids, test_ids


class SteelDefectDataset(Dataset):
    """Steel-defect images of the given ids with their class label."""

    def __init__(self, img_dir, image_ids, labels, transform=None):
        self.img_dir, self.transform = img_dir, transform
        self.data_list = list(image_ids)
        self.labels = [labels[i] for i in self.data_list]

    def __getitem__(self, index):
        image = Image.open(os.path.join(self.img_dir, self.data_list[index])).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.long)

    def __len__(self):
        return len(self.data_list)


def get_train_transforms():
    """Get training data transformations"""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=(-90, 90)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_test_transforms():
    """Get test/validation data transformations"""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def rearrange_data_by_class(dataset, n_class):
    """Rearrange data by class for Dirichlet sampling"""
    data_by_class = [[] for _ in range(n_class)]
    
    print("Rearranging data by class...")
    for i in trange(len(dataset)):
        image, label = dataset[i]
        data_by_class[label.item() if torch.is_tensor(label) else label].append((image, label))
    
    return data_by_class

def sample_class(SRC_N_CLASS, NUM_LABELS, user_id, label_random=False):
    """Sample classes for each user"""
    assert NUM_LABELS <= SRC_N_CLASS
    if label_random:
        source_classes = list(range(SRC_N_CLASS))
        random.shuffle(source_classes)
        return source_classes[:NUM_LABELS]
    else:
        return [(user_id + j) % SRC_N_CLASS for j in range(NUM_LABELS)]

def divide_train_data(data_by_class, SRC_CLASSES, NUM_USERS, min_sample, alpha=0.5, sampling_ratio=0.5):
    """Divide training data using Dirichlet distribution"""
    min_sample = len(SRC_CLASSES) * min_sample
    min_size = 0
    idx_batch = [{} for _ in range(NUM_USERS)]
    samples_per_user = [0 for _ in range(NUM_USERS)]
    
    print(f"Using Dirichlet alpha: {alpha}, sampling ratio: {sampling_ratio}")
    print(f"Total classes: {len(SRC_CLASSES)}")
    
    # Filter out empty classes
    non_empty_classes = [l for l in SRC_CLASSES if len(data_by_class[l]) > 0]
    print(f"Non-empty classes: {len(non_empty_classes)} out of {len(SRC_CLASSES)}")
    
    if len(non_empty_classes) == 0:
        raise ValueError("No classes have data! Check your dataset.")
    
    # Determine sampling
    attempts = 0
    max_attempts = 50
    
    while min_size < min_sample and attempts < max_attempts:
        attempts += 1
        print(f"Attempt {attempts}: Finding valid data separation...")
        idx_batch = [{} for _ in range(NUM_USERS)]
        samples_per_user = [0 for _ in range(NUM_USERS)]
        
        total_samples = sum(len(data_by_class[l]) for l in non_empty_classes)
        max_samples_per_user = max(1, int(sampling_ratio * total_samples / NUM_USERS))
        
        for l in non_empty_classes:
            if len(data_by_class[l]) == 0:
                continue
                
            # Get indices for this class
            idx_l = list(range(len(data_by_class[l])))
            np.random.shuffle(idx_l)
            
            if sampling_ratio < 1:
                samples_for_l = max(1, int(sampling_ratio * len(data_by_class[l])))
                samples_for_l = min(samples_for_l, len(idx_l))
                idx_l = idx_l[:samples_for_l]
            
            # If no indices left, skip this class
            if len(idx_l) == 0:
                continue
            
            # Dirichlet sampling from this label
            proportions = np.random.dirichlet(np.repeat(alpha, NUM_USERS))
            
            # Re-balance proportions
            proportions = np.array([p * (samples_per_user[u] < max_samples_per_user) 
                                   for u, p in enumerate(proportions)])
            
            # Avoid division by zero
            if proportions.sum() == 0:
                # If all users are at max, redistribute evenly
                proportions = np.ones(NUM_USERS) / NUM_USERS
            else:
                proportions = proportions / proportions.sum()
            
            # Calculate split points
            split_points = (np.cumsum(proportions) * len(idx_l)).astype(int)
            split_points = split_points[:-1]  # Remove last element
            
            # Split indices
            splits = np.split(idx_l, split_points)
            
            # Assign data to users
            for u, new_idx in enumerate(splits):
                if len(new_idx) > 0:
                    idx_batch[u][l] = new_idx.tolist()
                    samples_per_user[u] += len(idx_batch[u][l])
        
        min_size = min(samples_per_user) if samples_per_user else 0
        print(f"Min samples per user: {min_size}")
    
    if min_size < min_sample:
        print(f"Warning: Could not achieve minimum samples per user ({min_sample}). Got {min_size}")
    
    # Create user data
    X = [[] for _ in range(NUM_USERS)]
    y = [[] for _ in range(NUM_USERS)]
    Labels = [set() for _ in range(NUM_USERS)]
    
    print("Processing users...")
    for u, user_idx_batch in enumerate(idx_batch):
        for l, indices in user_idx_batch.items():
            if len(indices) == 0:
                continue
            # Get the actual data
            class_data = data_by_class[l]
            for idx in indices:
                if idx < len(class_data):
                    image, label = class_data[idx]
                    X[u].append(image)
                    y[u].append(label.item() if torch.is_tensor(label) else label)
                    Labels[u].add(l)
    
    return X, y, Labels, idx_batch, samples_per_user

def divide_test_data(NUM_USERS, SRC_CLASSES, test_dataset, Labels, unknown_test):
    """Divide test data for each user"""
    test_X = [[] for _ in range(NUM_USERS)]
    test_y = [[] for _ in range(NUM_USERS)]
    
    # Rearrange test data by class
    test_by_class = [[] for _ in range(len(SRC_CLASSES))]
    for i in trange(len(test_dataset)):
        image, label = test_dataset[i]
        label_val = label.item() if torch.is_tensor(label) else label
        if label_val < len(test_by_class):
            test_by_class[label_val].append((image, label_val))
    
    # Filter empty classes
    non_empty_classes = [l for l in SRC_CLASSES if len(test_by_class[l]) > 0]
    
    idx = {l: 0 for l in non_empty_classes}
    for user in trange(NUM_USERS):
        if unknown_test:
            user_sampled_labels = non_empty_classes
        else:
            user_sampled_labels = [l for l in Labels[user] if l in non_empty_classes]
        
        if not user_sampled_labels:
            # If user has no test labels, give them some from all classes
            user_sampled_labels = non_empty_classes[:min(2, len(non_empty_classes))]
        
        for l in user_sampled_labels:
            num_samples = max(1, int(len(test_by_class[l]) / NUM_USERS))
            if idx[l] + num_samples > len(test_by_class[l]):
                num_samples = len(test_by_class[l]) - idx[l]
            
            if num_samples > 0:
                for i in range(idx[l], idx[l] + num_samples):
                    image, label = test_by_class[l][i]
                    test_X[user].append(image)
                    test_y[user].append(label)
                idx[l] += num_samples
    
    return test_X, test_y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", "-f", type=str, default="pt", 
                       help="Format of saving: pt (torch.save), json", choices=["pt", "json"])
    parser.add_argument("--n_class", type=int, default=4, 
                       help="number of classification labels (default: 4 for steel defect)")
    parser.add_argument("--random_label", type=int, default=0, 
                       help="randomly sampling labels for each task")
    parser.add_argument("--dirname", type=str, default='', help="Directory name, optional")
    parser.add_argument("--min_sample", type=int, default=5, 
                       help="Min number of samples per user")
    parser.add_argument("--sampling_ratio", type=float, default=0.5, 
                       help="Ratio for sampling training samples")
    parser.add_argument("--unknown_test", type=int, default=0, 
                       help="Whether allow test label unseen for each user")
    parser.add_argument("--test_ratio", type=float, default=0.2, help="share of the images held out for testing")
    parser.add_argument("--max_per_class", type=int, default=0,
                        help="keep at most this many images per class (0 = all); balances the classes")
    parser.add_argument("--multi_defect", type=str, default="drop", choices=["drop", "first"],
                        help="images with several defect classes: leave out (default) or use the first class")
    parser.add_argument("--seed", type=int, default=0, help="seed of the train/test split and the partition")
    parser.add_argument("--alpha", type=float, default=0.1, 
                       help="alpha in Dirichlet distribution (smaller means larger heterogeneity)")
    parser.add_argument("--n_user", type=int, default=10, 
                       help="number of local clients")
    parser.add_argument("--data_dir", type=str, default='severstal-steel-defect-detection',
                       help="Base directory containing train.csv and images")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("="*50)
    print(f"Number of users: {args.n_user}")
    print(f"Number of classes: {args.n_class}")
    print(f"Min samples per user: {args.min_sample}")
    print(f"Alpha for Dirichlet: {args.alpha}")
    print(f"Sampling ratio: {args.sampling_ratio}")
    print(f"Data directory: {args.data_dir}")
    print("="*50)
    
    NUM_USERS = args.n_user
    NUM_CLASSES = 4  # Steel defect has 4 classes
    
    # Setup directory for train/test data
    path_prefix = f'u{args.n_user}-alpha{args.alpha}-ratio{args.sampling_ratio}'
    if args.dirname:
        path_prefix = args.dirname
    
    # Create data directory if it doesn't exist
    if not os.path.exists(path_prefix):
        os.makedirs(path_prefix)
    
    # Load datasets
    train_csv = os.path.join(args.data_dir, 'train.csv')
    train_img_dir = os.path.join(args.data_dir, 'train_images')
    test_img_dir = os.path.join(args.data_dir, 'test_images')
    
    print("Reading labels and splitting train / test by image...")
    labels = read_labels(train_csv, args.multi_defect)
    if args.max_per_class:
        # class-balanced subset: at most max_per_class images of every defect class (Severstal is ~80% class 3)
        rng_cap = random.Random(args.seed)
        keep = {}
        for c in sorted(set(labels.values())):
            ids = sorted(i for i, l in labels.items() if l == c)
            rng_cap.shuffle(ids)
            keep.update({i: c for i in ids[:args.max_per_class]})
        labels = keep
    print("Images per class:", {c: sum(1 for l in labels.values() if l == c) for c in sorted(set(labels.values()))})
    train_ids, test_ids = split_images(labels, args.test_ratio, args.seed)
    # training images use the augmenting transforms, test images ONLY the deterministic ones
    train_dataset = SteelDefectDataset(train_img_dir, train_ids, labels, transform=get_train_transforms())
    test_dataset = SteelDefectDataset(train_img_dir, test_ids, labels, transform=get_test_transforms())
    print(f"Images: {len(labels)} | train {len(train_dataset)} | test {len(test_dataset)} (disjoint)")

    # Get actual class distribution
    SRC_CLASSES = list(range(NUM_CLASSES))
    
    # Rearrange training data by class
    print("Rearranging training data by class...")
    train_by_class = rearrange_data_by_class(train_dataset, NUM_CLASSES)
    
    print("Class distribution:")
    for i, class_data in enumerate(train_by_class):
        print(f"  Class {i}: {len(class_data)} samples")
    
    # Check if all classes have data
    empty_classes = [i for i, data in enumerate(train_by_class) if len(data) == 0]
    if empty_classes:
        print(f"Warning: Classes {empty_classes} have no data!")
        # Remove empty classes from consideration
        SRC_CLASSES = [i for i in range(NUM_CLASSES) if i not in empty_classes]
        print(f"Using only classes: {SRC_CLASSES}")
    
    # Process training data
    print("\nProcessing training data with Dirichlet distribution...")
    X_train, y_train, Labels, idx_batch, samples_per_user = divide_train_data(
        train_by_class, SRC_CLASSES, NUM_USERS, args.min_sample, 
        args.alpha, args.sampling_ratio
    )
    
    # Create training dataset
    train_data_dict = {'users': [], 'user_data': {}, 'num_samples': []}
    for i in range(NUM_USERS):
        uname = f'f_{i:05d}'
        train_data_dict['users'].append(uname)
        if len(X_train[i]) > 0:
            # Stack images into tensor
            images = torch.stack(X_train[i])
            labels = torch.tensor(y_train[i], dtype=torch.long)
            train_data_dict['user_data'][uname] = {
                'x': images,
                'y': labels
            }
            train_data_dict['num_samples'].append(len(X_train[i]))
        else:
            print(f"Warning: User {i} has no samples")
            train_data_dict['user_data'][uname] = {
                'x': torch.tensor([]),
                'y': torch.tensor([])
            }
            train_data_dict['num_samples'].append(0)
    
    print(f"\nTraining samples per user: {train_data_dict['num_samples']}")
    
    # Process test data
    print("\nProcessing test data...")
    X_test, y_test = divide_test_data(
        NUM_USERS, SRC_CLASSES, test_dataset, Labels, args.unknown_test
    )
    
    # Create test dataset
    test_data_dict = {'users': [], 'user_data': {}, 'num_samples': []}
    for i in range(NUM_USERS):
        uname = f'f_{i:05d}'
        test_data_dict['users'].append(uname)
        if len(X_test[i]) > 0:
            images = torch.stack(X_test[i])
            labels = torch.tensor(y_test[i], dtype=torch.long)
            test_data_dict['user_data'][uname] = {
                'x': images,
                'y': labels
            }
            test_data_dict['num_samples'].append(len(X_test[i]))
        else:
            test_data_dict['user_data'][uname] = {
                'x': torch.tensor([]),
                'y': torch.tensor([])
            }
            test_data_dict['num_samples'].append(0)
    
    print(f"Test samples per user: {test_data_dict['num_samples']}")
    
    # Save train data
    os.makedirs(os.path.join(path_prefix, 'train'), exist_ok=True)
    os.makedirs(os.path.join(path_prefix, 'test'), exist_ok=True)
    train_path = os.path.join(path_prefix, 'train', 'train.pt')
    print(f"\nSaving training data to {train_path}")
    torch.save(train_data_dict, train_path)
    
    # Save test data
    test_path = os.path.join(path_prefix, 'test', 'test.pt')
    print(f"Saving test data to {test_path}")
    torch.save(test_data_dict, test_path)
    
    # Also save metadata
    metadata = {
        'num_users': NUM_USERS,
        'num_classes': NUM_CLASSES,
        'alpha': args.alpha,
        'sampling_ratio': args.sampling_ratio,
        'min_sample': args.min_sample,
        'samples_per_user': samples_per_user,
        'class_distribution': [len(c) for c in train_by_class],
        'train_samples_per_user': train_data_dict['num_samples'],
        'test_samples_per_user': test_data_dict['num_samples'],
        'label_distribution': {f'f_{i:05d}': list(Labels[i]) for i in range(NUM_USERS)}
    }
    
    metadata_path = os.path.join(path_prefix, 'metadata.json')
    print(f"Saving metadata to {metadata_path}")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Print summary
    print("\n" + "="*50)
    print("DATA GENERATION COMPLETE!")
    print("="*50)
    print(f"Users: {NUM_USERS}")
    print(f"Classes: {NUM_CLASSES}")
    print(f"Total train samples: {sum(train_data_dict['num_samples'])}")
    print(f"Total test samples: {sum(test_data_dict['num_samples'])}")
    print(f"Output directory: {path_prefix}")
    
    # Print label distribution per user
    print("\nLabel distribution per user:")
    for i in range(NUM_USERS):
        uname = f'f_{i:05d}'
        print(f"  {uname}: {sorted(Labels[i])}")

if __name__ == "__main__":
    main()