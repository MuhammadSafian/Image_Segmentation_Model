# Image Segmentation with U-Net (Person Segmentation)

> A deep learning computer vision project focused on semantic image segmentation to detect and segment people from backgrounds using a custom U-Net architecture.

**[Watch the Project Demo on LinkedIn](https://www.linkedin.com/posts/muhammad-safian-46a82b360_computervision-deeplearning-unet-activity-7374407709951094784-83wz?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFnSztIBAhMN76QyZl_7UWDbTtVFcdsVvTY)**

---

## Project Overview

Image segmentation is a crucial computer vision task where the goal is to classify each pixel of an image into a specific class. In this project, the model performs binary segmentation to isolate human figures (persons) from their surrounding backgrounds, which has wide applications in background removal, autonomous driving, and video editing.

## Key Features

- **Architecture:** Custom **U-Net** Architecture. U-Net is a convolutional neural network that consists of an encoder (downsampling) to capture context and a symmetric decoder (upsampling) to enable precise localization.
- **Dataset:** Trained on the [Supervisely Person Dataset (Filtered)](https://www.kaggle.com/datasets/tapakah68/supervisely-filtered-segmentation-person-dataset), a robust dataset containing thousands of images with high-quality pixel-level annotations for human segmentation.
- **Framework:** TensorFlow 2.x and Keras.
- **Data Augmentation:** Utilizes random horizontal and vertical flips during training to improve model generalization.
- **Pre-trained Model Included:** The fully trained model is saved as `image_segmentation.keras` for immediate inference without the need for retraining.

## Repository Contents

- `segmentation_model.ipynb`: The main training notebook. It covers data downloading (via Kaggle API), data preprocessing (resizing to 128x128, normalization), data augmentation, U-Net model construction, and the training loop with callbacks (EarlyStopping, ReduceLROnPlateau).
- `image_segmentation_test.ipynb`: A notebook dedicated to loading the trained model and visualizing its segmentation predictions on new test images.
- `image_segmentation.keras`: The saved HDF5/Keras model containing the trained weights.

## Training Details

- **Input Shape:** 128x128x3 (RGB Images)
- **Output Shape:** 128x128x1 (Binary Mask - Sigmoid Activation)
- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Epochs:** 50 (with Early Stopping)

## How to Use (Inference)

You can easily use the provided `.keras` model to segment people in your own images.

1. **Install Dependencies:**
   Ensure you have TensorFlow, OpenCV, and Matplotlib installed.
   ```bash
   pip install tensorflow opencv-python matplotlib
   ```

2. **Run Prediction (Python):**
   ```python
   import tensorflow as tf
   import cv2
   import numpy as np
   import matplotlib.pyplot as plt

   # Load the model
   model = tf.keras.models.load_model('image_segmentation.keras')

   # Load and preprocess your image
   img = cv2.imread('path/to/your/image.jpg')
   img_resized = cv2.resize(img, (128, 128))
   img_normalized = img_resized / 255.0
   img_input = np.expand_dims(img_normalized, axis=0)

   # Predict mask
   predicted_mask = model.predict(img_input)[0]

   # Visualize
   plt.imshow(img_resized[..., ::-1])
   plt.imshow(predicted_mask, cmap='jet', alpha=0.5) # Overlay mask
   plt.show()
   ```

## Author
Muhammad Safian
