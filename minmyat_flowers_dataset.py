"""
MerguiNet - Flower Classification using Transfer Learning

This script trains a deep learning model for flower species classification using
transfer learning with VGG16 as the base model.

Example usage:
    python minmyat_flowers_dataset.py --dataset flowers_dataset --output history.png
    python minmyat_flowers_dataset.py --dataset flowers_dataset --output history.png --epochs 20 --batch-size 64
    python minmyat_flowers_dataset.py -d flowers_dataset -o history.png -e 15 -lr 0.01
"""

# Import necessary packages
import numpy as np
import cv2
import os
import argparse
import logging
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import plot_model
from imutils import paths

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)

# Import local modules
from mmo.imagetoarraypreprocessor import ImageToArrayPreprocessor
from mmo.aspectawrepre import AspectAwarePreprocessor
from mmo.simpledatasetloader import SimpleDatasetLoader
from mmo.model.minivggnet import MerguiNet

def main():
    """Main training function for MerguiNet flower classification model."""
    # Construct the argument parser and parse the arguments
    ap = argparse.ArgumentParser(description='Train MerguiNet flower classification model')
    ap.add_argument('-d', '--dataset', required=True, help='Path to the input dataset')
    ap.add_argument('-o', '--output', required=True, help='Path to the output loss/accuracy plot')
    ap.add_argument('-m', '--model', type=str, default='model.h5', help='Path to save the trained model (default: model.h5)')
    ap.add_argument('-e', '--epochs', type=int, default=10, help='Number of epochs to train (default: 10)')
    ap.add_argument('-b', '--batch-size', type=int, default=32, help='Batch size for training (default: 32)')
    ap.add_argument('-lr', '--learning-rate', type=float, default=0.025, help='Learning rate for SGD optimizer (default: 0.025)')
    ap.add_argument('-s', '--image-size', type=int, default=64, help='Image size for resizing (default: 64)')
    args = vars(ap.parse_args())

    # Validate dataset path
    if not os.path.exists(args['dataset']):
        logging.error(f"Dataset path does not exist: {args['dataset']}")
        return

    if not os.path.isdir(args['dataset']):
        logging.error(f"Dataset path is not a directory: {args['dataset']}")
        return

    # Load images and extract class label names from image paths
    logging.info('Loading images...')
    imagePaths = list(paths.list_images(args['dataset']))

    if len(imagePaths) == 0:
        logging.error(f"No images found in dataset: {args['dataset']}")
        return

    classNames = [pt.split(os.path.sep)[-2] for pt in imagePaths]
    classNames = [str(x) for x in np.unique(classNames)]
    logging.info(f'Found {len(classNames)} classes: {", ".join(classNames)}')
    logging.info(f'Total images: {len(imagePaths)}')

    # Initialize image preprocessors
    image_size = args['image_size']
    aap = AspectAwarePreprocessor(image_size, image_size)
    iap = ImageToArrayPreprocessor()

    # Load dataset from disk and scale raw pixel intensities to range [0, 1]
    sdl = SimpleDatasetLoader(preprocessors=[aap, iap])
    (data, labels) = sdl.load(imagePaths, verbose=500)
    data = data.astype('float') / 255.0

    # Split data into training and testing sets (75% train, 25% test)
    (trainX, testX, trainY, testY) = train_test_split(data, labels, test_size=0.25, random_state=42)

    # Convert labels from integers to one-hot encoded vectors
    trainY = LabelBinarizer().fit_transform(trainY)
    testY = LabelBinarizer().fit_transform(testY)

    # Construct image generator for data augmentation
    aug = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Initialize the optimizer and model
    logging.info('Compiling model...')
    batch_size = args['batch_size']
    learning_rate = args['learning_rate']
    epochs = args['epochs']

    opt = SGD(learning_rate=learning_rate)
    model = MerguiNet.build(width=image_size, height=image_size, depth=3, classes=len(classNames))
    model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])

    # Train the network
    logging.info(f'Training network for {epochs} epochs with batch size {batch_size}...')
    H = model.fit(
        aug.flow(trainX, trainY, batch_size=batch_size),
        validation_data=(testX, testY),
        steps_per_epoch=len(trainX) // batch_size,
        epochs=epochs,
        verbose=1
    )

    # Evaluate the model
    logging.info('Evaluating the network...')
    predictions = model.predict(testX, batch_size=batch_size)
    print('\n' + '=' * 70)
    print('CLASSIFICATION REPORT')
    print('=' * 70)
    print(classification_report(testY.argmax(axis=1), predictions.argmax(axis=1), target_names=classNames))

    # Calculate and display test loss and accuracy
    score = model.evaluate(testX, testY, verbose=0)
    logging.info(f'Test loss: {score[0]:.4f}')
    logging.info(f'Test accuracy: {score[1] * 100:.2f}%')

    # Save the trained model
    model_path = args['model']
    logging.info(f'Saving model to {model_path}...')
    model.save(model_path)

    # Save the network architecture diagram
    logging.info('Saving model architecture diagram...')
    plot_model(model, to_file='merguinet.png', show_shapes=True)

    # Plot training loss and accuracy
    plt.style.use("classic")
    plt.figure()
    epochs_trained = len(H.history["loss"])
    plt.plot(np.arange(0, epochs_trained), H.history["loss"], label="train_loss")
    plt.plot(np.arange(0, epochs_trained), H.history["val_loss"], label="val_loss")
    plt.plot(np.arange(0, epochs_trained), H.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, epochs_trained), H.history["val_accuracy"], label="val_acc")
    plt.title("Training Loss and Accuracy")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend()
    plt.savefig(args["output"])

if __name__ == "__main__":
    main()
