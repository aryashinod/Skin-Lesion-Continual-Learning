# Class Incremental Continual Learning for Skin Lesion Classification

This project implements a Class Incremental Continual Learning (CICL) system for skin lesion classification using DenseNet201. The system addresses catastrophic forgetting when new lesion types are introduced incrementally.

## Overview

The project applies CICL strategies (replay, regularization, and knowledge distillation) to enable the model to learn new skin lesion classes without forgetting previously learned classes. It uses the HAM10000 and ISIC 2019 datasets, combined across 8 lesion classes and trained across 4 incremental tasks, achieving up to **86.6% task accuracy**.

## Features

- **Class Incremental Learning**: Model learns new classes incrementally without retraining on all data
- **Multiple CICL Strategies**:
  - **Replay/Exemplar Memory**: Stores representative samples from previous tasks (herding-based selection)
  - **Elastic Weight Consolidation (EWC)**: Regularization to prevent catastrophic forgetting
  - **Knowledge Distillation**: Transfers knowledge from previous model to current model
- **Data Preprocessing**: Label unification, data cleaning, augmentation, and normalization
- **Comprehensive Evaluation**: Overall accuracy, per-class metrics, and forgetting measures

## Project Structure

```
.
├── config.py                 # Configuration file
├── data_preprocessing.py     # Data loading and preprocessing
├── train.py                  # Training script
├── evaluate.py                # Evaluation script
├── demo.py
├── device_utils.py
├── fix_dependencies.py
├── test_data_loading.py
├── CUDA_SETUP.md
├── models/
│   ├── __init__.py
│   └── cicl_model.py         # CICL model implementation
├── docs/
│   └── project_report.pdf
├── results/
│   ├── evaluation_results0.json
│   ├── evaluation_results1.json
│   ├── evaluation_results2.json
│   ├── evaluation_results3.json
│   └── training_history_*.json
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Installation

### Prerequisites

**IMPORTANT: This code REQUIRES CUDA/GPU support and will NOT run on CPU.**

You need:
1. **NVIDIA GPU** with CUDA support (Compute Capability 3.5+)
2. **CUDA Toolkit** (11.8 or later recommended)
3. **cuDNN** (usually included with PyTorch)

### Install Dependencies

1. Clone or download this repository

2. Install PyTorch with CUDA support:
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

3. Install other dependencies:
```bash
pip install -r requirements.txt
```

4. Verify CUDA installation:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

## Dataset Setup

The datasets should be placed in the project root directory:

1. **HAM10000 Dataset**:
   - Place the dataset in `archive/` folder
   - Expected structure:
     ```
     archive/
     ├── HAM10000_metadata.csv
     ├── HAM10000_images_part_1/
     │   ├── ISIC_*.jpg
     └── HAM10000_images_part_2/
         ├── ISIC_*.jpg
     ```

2. **ISIC 2019 Dataset**:
   - Place the dataset in `isic_2019/` folder
   - Expected structure:
     ```
     isic_2019/
     ├── ISIC_2019_Training_GroundTruth.csv
     ├── ISIC_2019_Training_Metadata.csv
     ├── AK/          (Actinic keratoses)
     │   ├── ISIC_*.jpg
     ├── BCC/         (Basal cell carcinoma)
     ├── BKL/         (Benign keratosis)
     ├── DF/          (Dermatofibroma)
     ├── MEL/         (Melanoma)
     ├── NV/          (Melanocytic nevi)
     ├── SCC/         (Squamous cell carcinoma)
     └── VASC/        (Vascular lesions)
     ```

## Usage

### Testing Data Loading

First, verify that your datasets are loaded correctly:

```bash
python test_data_loading.py
```

This will check if both datasets are found and can be loaded properly.

### Training

Train the model with incremental learning:

```bash
python train.py
```

The training process:
1. Combines HAM10000 and ISIC 2019 datasets
2. Unifies labels across datasets
3. Splits data into incremental tasks (4 tasks by default)
4. Trains model on each task sequentially
5. Applies CICL strategies to prevent forgetting
6. Saves checkpoints after each task

### Evaluation

Evaluate a trained model:

```bash
python evaluate.py --checkpoint models/task_0_checkpoint.pth
```

Evaluate on a specific task:
```bash
python evaluate.py --checkpoint models/task_3_checkpoint.pth --task_id 3
```

The evaluation script computes:
- Overall accuracy
- Per-class accuracy, precision, recall, and F1 score
- Confusion matrix
- Forgetting measures

## Configuration

Edit `config.py` to customize:

- **Device settings**: CUDA device selection, mixed precision training
- **Model parameters**: Learning rate, batch size, epochs per task
- **CICL strategies**: Enable/disable replay, regularization, knowledge distillation
- **Data augmentation**: Augmentation probability, mixup parameters
- **Memory settings**: Exemplar memory size, replay ratio

### GPU Memory Optimization

The code automatically adjusts batch size based on available GPU memory:
- **24GB+ GPUs** (RTX 3090, A100): Batch size × 2
- **12-24GB GPUs** (RTX 3080, RTX 4070): Default batch size
- **8-12GB GPUs** (RTX 3070, RTX 4060): Batch size ÷ 2
- **<8GB GPUs** (GTX 1660, RTX 3050): Batch size ÷ 4

You can manually adjust `BATCH_SIZE` in `config.py` if needed.

## Model Architecture

- **Base Model**: DenseNet201 (pretrained on ImageNet)
- **Classifier**: Custom fully connected layers with dropout
- **Input Size**: 224x224 RGB images
- **Output**: 8 classes (AKIEC, BCC, BKL, DF, MEL, NV, SCC, VASC)

## CICL Strategies

### 1. Replay/Exemplar Memory
- Stores representative samples from each class using herding selection
- Replays stored samples during training on new tasks
- Configurable memory size per class

### 2. Elastic Weight Consolidation (EWC)
- Computes Fisher Information Matrix for important parameters
- Adds regularization term to prevent large changes in important weights
- Lambda parameter controls regularization strength

### 3. Knowledge Distillation
- Uses soft targets from previous model
- Transfers knowledge through temperature-scaled softmax
- Helps maintain performance on previous tasks

## Results

The model was trained across 4 incremental tasks, achieving up to **86.6% task accuracy**.

Evaluated using:
- **Overall Accuracy**: Accuracy across all classes
- **Per-Class Metrics**: Precision, recall, F1 score for each class
- **Forgetting Measure**: Difference between peak and final accuracy on previous tasks

Results are saved in the `results/` directory as JSON files (`evaluation_results0-3.json`, `training_history_*.json`).

## Citation

If you use this code, please cite the underlying techniques this project builds on:

```
Li, Zhizhong and Derek Hoiem. "Learning without Forgetting".
In: European Conference on Computer Vision (ECCV). Springer, 2016.

Kirkpatrick, James et al. "Overcoming catastrophic forgetting in neural networks".
In: Proceedings of the National Academy of Sciences (PNAS) 114.13 (2017).
```

## License

This project is for research purposes.

## Contact

For questions or issues, please open an issue in the repository.
