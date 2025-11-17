#!/usr/bin/env python3
"""
Script to train medical image classification models
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
import os
import argparse
import logging
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalImageDataset(Dataset):
    """Medical image dataset"""

    def __init__(self, image_dir, labels_file, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.samples = []

        # Load labels
        if os.path.exists(labels_file):
            with open(labels_file, 'r') as f:
                for line in f:
                    img_path, label = line.strip().split(',')
                    self.samples.append((img_path, int(label)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(os.path.join(self.image_dir, img_path)).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def create_model(model_type, num_classes, pretrained=True):
    """Create model architecture"""
    if model_type == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
    elif model_type == 'efficientnet':
        model = models.efficientnet_b0(pretrained=pretrained)
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_type}")

    return model


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(dataloader), 100. * correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = 100. * (all_preds == all_labels).sum() / len(all_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted'
    )

    # AUC-ROC for binary classification
    auc = None
    if all_probs.shape[1] == 2:
        auc = roc_auc_score(all_labels, all_probs[:, 1])

    return running_loss / len(dataloader), accuracy, precision, recall, f1, auc


def main():
    parser = argparse.ArgumentParser(description='Train medical image classifier')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['chest_xray', 'retinal', 'skin_lesion'],
                        help='Dataset to train on')
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=['resnet50', 'efficientnet'],
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--output-dir', type=str, default='./data/models',
                        help='Output directory for models')

    args = parser.parse_args()

    # Setup device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Dataset configuration
    dataset_configs = {
        'chest_xray': {'num_classes': 2, 'data_dir': './data/raw/chest_xray'},
        'retinal': {'num_classes': 5, 'data_dir': './data/raw/retinal'},
        'skin_lesion': {'num_classes': 7, 'data_dir': './data/raw/skin_lesion'}
    }

    config = dataset_configs[args.dataset]

    # Create datasets (this is a template - actual implementation would load real data)
    logger.info(f"Loading {args.dataset} dataset...")
    logger.warning("Note: This is a template. Replace with actual dataset loading.")

    # Create model
    logger.info(f"Creating {args.model} model for {config['num_classes']} classes...")
    model = create_model(args.model, config['num_classes'], pretrained=True)
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                       patience=5, verbose=True)

    # Training loop
    best_acc = 0.0
    logger.info("Starting training...")

    for epoch in range(args.epochs):
        logger.info(f"\nEpoch {epoch+1}/{args.epochs}")

        # Note: Actual training would use real dataloaders
        logger.info("Training placeholder - add real dataloaders")

        # Save checkpoint
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(
                args.output_dir,
                f"{args.model}_{args.dataset}_epoch{epoch}.pth"
            )
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")

    # Save final model
    final_path = os.path.join(args.output_dir, f"{args.model}_{args.dataset}.pth")
    torch.save(model.state_dict(), final_path)
    logger.info(f"Training complete! Model saved to: {final_path}")


if __name__ == '__main__':
    main()
