# Dataset Guide

This guide provides instructions for obtaining, preparing, and using medical imaging datasets for training the AI Health Diagnostics Assistant models.

## ⚠️ Important Legal & Ethical Considerations

Before using any medical dataset:
1. **Review and accept terms of use**
2. **Verify you have proper authorization** for your use case
3. **Comply with data protection regulations** (HIPAA, GDPR, etc.)
4. **Ensure patient consent** where applicable
5. **Maintain data security** at all times

## Available Datasets

### 1. Chest X-Ray Images (Pneumonia Detection)

**Source**: Kaggle - Paul Mooney
**URL**: https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia

**Description**:
- 5,863 chest X-ray images (JPEG)
- 2 classes: Normal, Pneumonia
- Organized into train, validation, test sets

**Citation**:
```
Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018),
"Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification",
Mendeley Data, V2, doi: 10.17632/rscbjbr9sj.2
```

**Download Instructions**:
```bash
# Install Kaggle CLI
pip install kaggle

# Configure API credentials
# 1. Go to https://www.kaggle.com/account
# 2. Create new API token
# 3. Place kaggle.json in ~/.kaggle/

# Download dataset
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia

# Extract
unzip chest-xray-pneumonia.zip -d data/raw/chest_xray/
```

**Data Structure**:
```
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

### 2. Diabetic Retinopathy Detection

**Source**: Kaggle Competition
**URL**: https://www.kaggle.com/c/diabetic-retinopathy-detection

**Description**:
- 35,126 retinal images
- 5 classes: No DR, Mild, Moderate, Severe, Proliferative DR
- High-resolution retinal photographs

**Classes**:
- 0: No diabetic retinopathy
- 1: Mild diabetic retinopathy
- 2: Moderate diabetic retinopathy
- 3: Severe diabetic retinopathy
- 4: Proliferative diabetic retinopathy

**Download**:
```bash
kaggle competitions download -c diabetic-retinopathy-detection
unzip diabetic-retinopathy-detection.zip -d data/raw/retinal/
```

### 3. HAM10000 Skin Lesion Dataset

**Source**: Harvard Dataverse / Kaggle
**URL**: https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000

**Description**:
- 10,015 dermatoscopic images
- 7 classes of skin lesions
- Includes metadata (age, sex, localization)

**Classes**:
- Melanocytic nevi (nv)
- Melanoma (mel)
- Benign keratosis (bkl)
- Basal cell carcinoma (bcc)
- Actinic keratoses (akiec)
- Vascular lesions (vasc)
- Dermatofibroma (df)

**Citation**:
```
Tschandl, P., Rosendahl, C. & Kittler, H.
The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.
Sci. Data 5, 180161 (2018).
```

**Download**:
```bash
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
unzip skin-cancer-mnist-ham10000.zip -d data/raw/skin_lesion/
```

## Data Preprocessing

### Image Preprocessing Pipeline

```python
from torchvision import transforms

# Training transforms (with augmentation)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
])

# Validation/Test transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
])
```

### Data Quality Checks

Before training, verify:
1. **Image integrity**: No corrupted files
2. **Class balance**: Check distribution across classes
3. **Image quality**: Sufficient resolution and contrast
4. **Metadata**: Verify labels are correct
5. **Privacy**: Ensure PHI is removed

## Dataset Split

Recommended splits:
- **Training**: 70-80%
- **Validation**: 10-15%
- **Test**: 10-15%

```python
from sklearn.model_selection import train_test_split

# Stratified split to maintain class balance
train_val, test = train_test_split(
    dataset, test_size=0.15, stratify=labels, random_state=42
)
train, val = train_test_split(
    train_val, test_size=0.176, stratify=train_val_labels, random_state=42
)  # 0.176 of 0.85 ≈ 0.15 of total
```

## Data Augmentation

For limited datasets, apply augmentation:

```python
import albumentations as A

augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.Rotate(limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussianBlur(p=0.2),
    A.ElasticTransform(p=0.2),
])
```

## Privacy & Compliance

### De-identification Checklist

- [ ] Remove DICOM metadata (patient name, ID, DOB)
- [ ] Strip EXIF data from images
- [ ] Anonymize folder/file names
- [ ] Remove embedded text in images
- [ ] Hash identifiers if needed for tracking

### Script for De-identification

```python
from PIL import Image
import os

def remove_exif(image_path, output_path):
    """Remove EXIF data from image"""
    image = Image.open(image_path)
    data = list(image.getdata())
    image_without_exif = Image.new(image.mode, image.size)
    image_without_exif.putdata(data)
    image_without_exif.save(output_path)
```

## Training Best Practices

1. **Start with pre-trained models** (ImageNet weights)
2. **Use transfer learning** for small datasets
3. **Monitor for overfitting** (use early stopping)
4. **Track metrics**: AUC-ROC, precision, recall, F1
5. **Perform cross-validation** for robust evaluation
6. **Test on diverse populations** to detect bias
7. **Document everything** in model cards

## Ethical Considerations

### Bias Mitigation

- Ensure diverse representation (age, sex, ethnicity)
- Test performance across demographic groups
- Report disparities in model card
- Adjust training if bias detected

### Data Usage Rights

Only use datasets for:
- Research and education
- Non-commercial applications (unless licensed)
- Purposes specified in dataset terms

### Patient Privacy

- Store data encrypted
- Use secure compute environments
- Minimize data retention
- Follow institutional review board (IRB) requirements

## Additional Resources

### Public Medical Imaging Datasets

- **CheXpert**: https://stanfordmlgroup.github.io/competitions/chexpert/
- **MIMIC-CXR**: https://physionet.org/content/mimic-cxr/
- **NIH Chest X-rays**: https://nihcc.app.box.com/v/ChestXray-NIHCC
- **ISIC Skin Lesions**: https://www.isic-archive.com/

### Medical Ontologies

- **SNOMED CT**: https://www.snomed.org/
- **ICD-10**: https://www.who.int/classifications/icd/
- **UMLS**: https://www.nlm.nih.gov/research/umls/

## Support

For questions about datasets:
- Check dataset documentation
- Contact dataset authors
- Review Kaggle discussions
- Consult project documentation

---

**Remember**: Always prioritize patient privacy and follow ethical guidelines when working with medical data.
