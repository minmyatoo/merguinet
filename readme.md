## MerguiNet 🌼

A deep learning project for flower species classification using transfer learning with VGG16.

- **Creator:** Min Myat Oo
- **Project:** Final project for MCVT Deep Learning Foundation Class
- **Model:** Transfer learning with VGG16 (pre-trained on ImageNet)
- **Dataset:** 17 flower species, 1,360 images (80 per class)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1CoYl1dZUnxtkNRxVYl9j9IhUjCqrFvw4?usp=sharing)

![Test Image 1](https://raw.githubusercontent.com/minmyatoo/merguinet/master/img/test82.png)
![Test Image 2](https://github.com/minmyatoo/merguinet/blob/master/img/82.png)
![Model Architecture](https://raw.githubusercontent.com/minmyatoo/merguinet/master/img/merguinet.png)

## Features

- **Transfer Learning**: Uses pre-trained VGG16 as a feature extractor
- **Data Augmentation**: Rotation, shifts, shear, zoom, and horizontal flip
- **Configurable Training**: Command-line arguments for all hyperparameters
- **Proper Logging**: Structured logging for training progress
- **Model Persistence**: Automatic model saving and architecture visualization
- **Type Hints**: Full type annotations for better code quality
- **CI/CD Pipeline**: Automated testing and validation with GitHub Actions

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

### Dependencies

- Python 3.8+
- TensorFlow 2.13.0
- OpenCV 4.8.0
- scikit-learn 1.3.0
- NumPy 1.24.3
- Matplotlib 3.7.2
- imutils 0.5.4

## Usage

### Basic Usage

```bash
python minmyat_flowers_dataset.py --dataset flowers_dataset --output history.png
```

### Advanced Usage with Custom Parameters

```bash
# Train for 20 epochs with batch size 64
python minmyat_flowers_dataset.py \
    --dataset flowers_dataset \
    --output history.png \
    --epochs 20 \
    --batch-size 64 \
    --model my_model.h5

# Use custom learning rate and image size
python minmyat_flowers_dataset.py \
    -d flowers_dataset \
    -o history.png \
    -e 15 \
    -lr 0.01 \
    -s 128
```

### Command-Line Arguments

| Argument | Short | Description | Default |
|----------|-------|-------------|---------|
| `--dataset` | `-d` | Path to the input dataset | *Required* |
| `--output` | `-o` | Path to save the training plot | *Required* |
| `--model` | `-m` | Path to save the trained model | `model.h5` |
| `--epochs` | `-e` | Number of training epochs | `10` |
| `--batch-size` | `-b` | Batch size for training | `32` |
| `--learning-rate` | `-lr` | Learning rate for SGD | `0.025` |
| `--image-size` | `-s` | Image size for resizing | `64` |

### For Google Colab

```bash
# Clone the repository
!git clone -l -s git://github.com/minmyatoo/merguinet.git cloned-repo
%cd cloned-repo

# Run the script
!python minmyat_flowers_dataset.py --dataset flowers_dataset --output history.png
```

## Model Architecture

MerguiNet uses transfer learning with the following architecture:

1. **VGG16 Base** (frozen, pre-trained on ImageNet)
2. **Flatten Layer**
3. **Batch Normalization**
4. **Dense Layer** (512 units, ReLU activation)
5. **Dropout** (0.5)
6. **Batch Normalization**
7. **Output Layer** (softmax activation)

## Dataset Structure

The dataset should be organized as follows:

```
flowers_dataset/
├── bluebell/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── buttercup/
│   └── ...
├── crocus/
│   └── ...
└── ...
```

## Flower Classes

The model can classify the following 17 flower species:
- Bluebell
- Buttercup
- Coltsfoot
- Cowslip
- Crocus
- Daffodil
- Daisy
- Dandelion
- Fritillary
- Iris
- Lily Valley
- Pansy
- Snowdrop
- Sunflower
- Tiger Lily
- Tulip
- Windflower

## Project Structure

```
merguinet/
├── mmo/                           # Custom preprocessing modules
│   ├── __init__.py
│   ├── aspectawrepre.py          # Aspect-aware preprocessor
│   ├── imagetoarraypreprocessor.py
│   ├── simplepreprocessor.py
│   ├── simpledatasetloader.py
│   └── model/
│       ├── __init__.py
│       └── minivggnet.py         # MerguiNet model
├── minmyat_flowers_dataset.py    # Main training script
├── requirements.txt
└── readme.md
```

## CI/CD

The project includes a GitHub Actions CI/CD pipeline that:
- Validates code with flake8
- Checks package structure integrity
- Runs quick training tests (2 epochs) on master branch only
- Uses Python 3.8 with pip caching for faster builds

## Credits

Thank you for your kindness! 🙏

| Credit | Link |
|--------|------|
| Scikit-learn | [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/) |
| Preprocessing | [https://github.com/CzJakethedog/preprocessing](https://github.com/CzJakethedog/preprocessing) |
| VGG16 Paper | [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) |

## License

This is an educational project for the MCVT Deep Learning Foundation Class.