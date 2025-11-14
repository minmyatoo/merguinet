"""Simple image preprocessing for basic resizing operations."""

import cv2
import numpy as np
from typing import Optional


class SimplePreprocessor:
    """
    Basic image preprocessor that resizes images to a fixed size.

    This preprocessor performs simple resizing without maintaining aspect ratio.
    Use AspectAwarePreprocessor if aspect ratio preservation is needed.

    Attributes:
        width (int): Target width for the output image.
        height (int): Target height for the output image.
        interpolation (int): OpenCV interpolation method for resizing.
    """

    def __init__(self, width: int, height: int, interpolation: int = cv2.INTER_AREA):
        """
        Initialize the SimplePreprocessor.

        Args:
            width: The target width for resizing.
            height: The target height for resizing.
            interpolation: The interpolation method (default: cv2.INTER_AREA).
        """
        self.width = width
        self.height = height
        self.interpolation = interpolation

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Resize an image to a fixed size.

        Args:
            image: The input image as a NumPy array.

        Returns:
            The resized image.
        """
        return cv2.resize(image, (self.width, self.height), interpolation=self.interpolation)
