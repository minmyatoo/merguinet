"""Simple dataset loader for loading and preprocessing image datasets."""

import numpy as np
import cv2
import os
import logging
from typing import List, Tuple, Optional


class SimpleDatasetLoader:
    """
    Dataset loader that loads images from disk and applies preprocessing.

    This class expects images to be organized in a directory structure where
    each subdirectory represents a class label:
        dataset/
            class1/
                image1.jpg
                image2.jpg
            class2/
                image1.jpg
                image2.jpg

    Attributes:
        preprocessors (list): List of preprocessor objects to apply to each image.
    """

    def __init__(self, preprocessors: Optional[List] = None):
        """
        Initialize the SimpleDatasetLoader.

        Args:
            preprocessors: A list of image preprocessor objects.
                          Each must have a preprocess() method.
        """
        self.preprocessors = preprocessors if preprocessors else []

    def load(self, imagePaths: List[str], verbose: int = -1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load images from file paths and apply preprocessors.

        Args:
            imagePaths: A list of file paths to images.
            verbose: Verbosity level. If > 0, prints progress every 'verbose' images.

        Returns:
            A tuple containing:
                - data: NumPy array of preprocessed images
                - labels: NumPy array of string labels extracted from directory names
        """
        data = []
        labels = []

        for (i, imagePath) in enumerate(imagePaths):
            try:
                # Load the image and extract the class label from directory name
                # Expects path format: /path/to/dataset/{class}/{image}.jpg
                image = cv2.imread(imagePath)

                if image is None:
                    logging.warning(f"Could not read image: {imagePath}")
                    continue

                label = os.path.basename(os.path.dirname(imagePath))

                # Apply all preprocessors sequentially
                for preprocessor in self.preprocessors:
                    image = preprocessor.preprocess(image)

                # Append the processed image and label
                data.append(image)
                labels.append(label)

                # Show progress update every 'verbose' images
                if verbose > 0 and i > 0 and (i + 1) % verbose == 0:
                    logging.info(f"Processed {i + 1}/{len(imagePaths)} images")

            except Exception as e:
                logging.error(f"Failed to load/process image: {imagePath}. Error: {e}")
                continue  # Continue processing remaining images

        return (np.array(data), np.array(labels))
