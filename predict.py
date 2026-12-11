from pathlib import Path

import tensorflow as tf
import numpy as np
import pandas as pd

# Project structure
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / 'models' / 'combined_model.keras'
TEST_DIR = PROJECT_DIR / 'final_test_images'
RESULTS_DIR = PROJECT_DIR / 'results'
BATCH_SIZE = 32
CLASS_NAMES = ['Authentic', 'Counterfeit']

def predict_unseen_images(network, image_dir, output_csv):
    image_dir = Path(image_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(f'Test directory not found: {image_dir}')
    
    # Supported image formats
    supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}

    # Find all images
    image_paths = sorted([path for path in image_dir.rglob('*')
     if path.is_file() and path.suffix.lower() in supported_extensions])
    
    if not image_paths:
        raise ValueError(f'No supported images found in {image_dir}')

    img_height = int(network.input_shape[1])
    img_width = int(network.input_shape[2])
    
    identifiers = []
    predicted_labels = []

    # Process images in batches
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start:start + BATCH_SIZE]
        batch_images = []

        # Load and preprocess images
        for path in batch_paths:
            try:
                # Load and resize exactly like training (image_dataset_from_directory).
                # load_img smooths images when it shrinks them, which acts like a blur.
                img = tf.image.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
                img = tf.image.resize(img, (img_height, img_width), method="bilinear")
                image_array = img.numpy()
                batch_images.append(image_array)
            except Exception as error:
                raise RuntimeError(f'Failed to load image: {path}') from error
        
        # Convert images into a batch
        batch = np.stack(batch_images)

        # Predict class probabilities
        probabilities = network.predict(batch, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        identifiers.extend([str(path.relative_to(image_dir)) for path in batch_paths])
        predicted_labels.extend(predictions.tolist())

    # Create classification results
    results = pd.DataFrame({
        'Image Identifier': identifiers,
        'Predicted Label': predicted_labels
    })
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_csv, index=False)

    print(f'\nSuccessfully classified {len(results)} images.')
    print(f'\nPrediction Summary:')
    for label, count in results['Predicted Label'].value_counts().sort_index().items():
        print(f'{label} ({CLASS_NAMES[label]}): {count}')
    print(f'\nResults saved to {output_csv}')

    return results

def main():
    # Check for existing model
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Trained model not found: {MODEL_PATH}')
    
    # Load trained model
    print('Loading trained Counterfeit IC Detector...')
    model = tf.keras.models.load_model(MODEL_PATH)
    print('Model loaded successfully.')

    # Specify test image directory and output file
    test_dir = PROJECT_DIR / 'final_test_images'
    output_csv = RESULTS_DIR / 'final_predictions.csv'

    # Classify unseen images
    predictions = predict_unseen_images(model, test_dir, output_csv)

    print('\nClassification Results:')
    print(predictions.to_string(index=False))

if __name__ == '__main__':
    main()