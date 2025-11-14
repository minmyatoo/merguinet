"""Aspect-aware image preprocessing for maintaining aspect ratio during resizing."""

import imutils
import cv2
import numpy as np
from typing import Optional


class AspectAwarePreprocessor:
    """
    Preprocessor that maintains aspect ratio while resizing images.

    This preprocessor first resizes the image along the smaller dimension,
    then crops the larger dimension to achieve the target size while
    preserving the aspect ratio as much as possible.

    Attributes:
        width (int): Target width for the output image.
        height (int): Target height for the output image.
        interpolation (int): OpenCV interpolation method for resizing.
    """

    def __init__(self, width: int, height: int, interpolation: int = cv2.INTER_AREA):
        """
        Initialize the AspectAwarePreprocessor.

        Args:
            width: Target width for the output image.
            height: Target height for the output image.
            interpolation: OpenCV interpolation method (default: cv2.INTER_AREA).
        """
        self.width = width
        self.height = height
        self.interpolation = interpolation

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess an image while maintaining aspect ratio.

        Args:
            image: Input image as a NumPy array.

        Returns:
            Preprocessed image resized to (width, height).
        """
        # Get the dimensions of the input image
        (h, w) = image.shape[:2]

        # Initialize delta values for cropping
        dW = 0
        dH = 0

        # Determine whether to resize along width or height
        if w < h:
            image = imutils.resize(image, width=self.width, inter=self.interpolation)
            dH = int((image.shape[0] - self.height) / 2.0)
        else:
            image = imutils.resize(image, height=self.height, inter=self.interpolation)
            dW = int((image.shape[1] - self.width) / 2.0)

        # Get the updated dimensions after resizing
        (h, w) = image.shape[:2]

        # Crop the image based on the calculated deltas
        image = image[dH:h - dH, dW:w - dW]

        # Resize the image to the provided spatial dimensions for consistency
        return cv2.resize(image, (self.width, self.height), interpolation=self.interpolation)
