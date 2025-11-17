#!/usr/bin/env python3
"""
Script to download public medical imaging datasets
"""
import os
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DATASET_INFO = {
    'chest_xray': {
        'name': 'Chest X-Ray Images (Pneumonia)',
        'source': 'Kaggle',
        'url': 'https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia',
        'description': 'Chest X-ray images for pneumonia detection',
        'classes': 2,
        'images': 5863
    },
    'retinal': {
        'name': 'Diabetic Retinopathy Detection',
        'source': 'Kaggle',
        'url': 'https://www.kaggle.com/c/diabetic-retinopathy-detection',
        'description': 'Retinal images for diabetic retinopathy detection',
        'classes': 5,
        'images': 35126
    },
    'skin_lesion': {
        'name': 'HAM10000 Skin Lesion Dataset',
        'source': 'Kaggle',
        'url': 'https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000',
        'description': 'Dermatoscopic images of skin lesions',
        'classes': 7,
        'images': 10015
    }
}


def download_dataset(dataset_name):
    """Download dataset from source"""
    if dataset_name not in DATASET_INFO:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    info = DATASET_INFO[dataset_name]

    logger.info(f"Dataset: {info['name']}")
    logger.info(f"Source: {info['source']}")
    logger.info(f"URL: {info['url']}")
    logger.info(f"Description: {info['description']}")
    logger.info(f"Classes: {info['classes']}")
    logger.info(f"Images: {info['images']}")

    logger.info("\n" + "="*60)
    logger.info("DOWNLOAD INSTRUCTIONS")
    logger.info("="*60)
    logger.info("\nTo download this dataset:")
    logger.info("1. Visit the URL above")
    logger.info("2. Create a Kaggle account if you don't have one")
    logger.info("3. Accept the competition/dataset terms")
    logger.info("4. Download the dataset using Kaggle CLI or web interface")
    logger.info("\nUsing Kaggle CLI:")
    logger.info("  pip install kaggle")
    logger.info("  kaggle competitions download -c [competition-name]")
    logger.info("  or")
    logger.info("  kaggle datasets download -d [dataset-name]")
    logger.info("\n5. Extract to: ./data/raw/" + dataset_name)
    logger.info("="*60)


def main():
    parser = argparse.ArgumentParser(description='Download medical imaging datasets')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['chest_xray', 'retinal', 'skin_lesion', 'all'],
                        help='Dataset to download')

    args = parser.parse_args()

    if args.dataset == 'all':
        for dataset_name in DATASET_INFO.keys():
            download_dataset(dataset_name)
            print("\n")
    else:
        download_dataset(args.dataset)


if __name__ == '__main__':
    main()
