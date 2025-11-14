"""
MerguiNet model architecture using transfer learning with VGG16.

This module implements the MerguiNet architecture, which uses a pre-trained VGG16
model as a feature extractor and adds custom classification layers on top.
"""

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    BatchNormalization,
    Flatten,
    Dropout,
    Dense,
    Input,
)


class MerguiNet:
    """
    MerguiNet model for image classification using transfer learning.

    This model uses VGG16 pre-trained on ImageNet as a fixed feature extractor
    and adds custom fully-connected layers for classification.
    """

    @staticmethod
    def build(width: int, height: int, depth: int, classes: int) -> Model:
        """
        Build the MerguiNet model architecture.

        Args:
            width: Input image width.
            height: Input image height.
            depth: Number of channels (3 for RGB images).
            classes: Number of output classes for classification.

        Returns:
            Compiled Keras Model ready for training.

        Architecture:
            - VGG16 base (frozen, pre-trained on ImageNet)
            - Flatten layer
            - BatchNormalization
            - Dense(512, relu)
            - Dropout(0.5)
            - BatchNormalization
            - Dense(classes, softmax)
        """
        inputShape = (height, width, depth)

        # Load the pre-trained VGG16 model without the top classification layers
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_tensor=Input(shape=inputShape)
        )

        # Freeze the weights of the pre-trained VGG16 layers
        # This uses VGG16 as a fixed feature extractor
        for layer in base_model.layers:
            layer.trainable = False

        # Build custom classification head
        x = base_model.output
        x = Flatten()(x)
        x = BatchNormalization()(x)
        x = Dense(512, activation='relu', name='fc1')(x)
        x = Dropout(0.5)(x)
        x = BatchNormalization()(x)
        x = Dense(classes, activation='softmax', name='predictions')(x)

        # Create the final model
        model = Model(inputs=base_model.input, outputs=x, name='MerguiNet')

        # Display model architecture
        model.summary()

        return model
