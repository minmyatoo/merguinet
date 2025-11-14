"""Image to array preprocessor for converting images to NumPy arrays."""

from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from typing import Optional


class ImageToArrayPreprocessor:
    """
    Preprocessor to convert images to NumPy arrays using Keras conventions.

    This preprocessor converts images to NumPy arrays with proper formatting
    for use with Keras/TensorFlow models. It handles channel ordering
    according to the specified data format.

    Attributes:
        dataFormat (str): The image data format ('channels_last' or 'channels_first').
    """

    def __init__(self, dataFormat: Optional[str] = None):
        """
        Initialize the ImageToArrayPreprocessor.

        Args:
            dataFormat: The image data format ('channels_last' or 'channels_first').
                       If None, uses Keras default (typically 'channels_last').
        """
        self.dataFormat = dataFormat

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Convert an image to a NumPy array with proper formatting.

        Args:
            image: The input image (can be PIL Image or NumPy array).

        Returns:
            The NumPy array representation of the input image.
        """
        return img_to_array(image, data_format=self.dataFormat)
