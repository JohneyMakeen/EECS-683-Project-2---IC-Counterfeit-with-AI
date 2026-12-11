from pathlib import Path

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shutil

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR / 'dataset'
RESULTS_DIR = PROJECT_DIR / 'results'
MODEL_DIR = PROJECT_DIR / 'models'

# Configuration
BATCH_SIZE = 32 # number of training samples processed by the neural network before the model's weights are updated via backpropagation
IMG_HEIGHT = 256 # 2560 (has to be lowered)
IMG_WIDTH = 192  # 1920
SEED = 42 # Random seed to maintain identical results
NUM_EPOCHS = 10
CLASS_NAMES = ['Authentic', 'Counterfeit']
MODEL_PATH = MODEL_DIR / 'combined_model.keras'

def evaluate_dataset(network, dataset, include_report=False, image_paths=None):
    true_labels = []
    predicted_labels = []
    all_probabilities = []

    for images, labels in dataset:
        probabilities = network(images, training=False).numpy()
        true_labels.extend(np.argmax(labels.numpy(), axis=1))
        predicted_labels.extend(np.argmax(probabilities, axis=1))
        all_probabilities.extend(probabilities.tolist())

    metrics = {
        'Accuracy': accuracy_score(true_labels, predicted_labels),
        'Precision': precision_score(true_labels, predicted_labels, pos_label=1, zero_division=0),
        'Recall': recall_score(true_labels, predicted_labels, pos_label=1, zero_division=0),
        'F1': f1_score(true_labels, predicted_labels, pos_label=1, zero_division=0)
    }

    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])

    report = None
    if include_report:
        report = classification_report(true_labels, predicted_labels, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0)

    # Optional per-image prediction details
    prediction_details = None
    if image_paths is not None:
        if len(image_paths) != len(true_labels):
            raise ValueError("Number of image paths does not match number of evaluated images.")
        
        records = []
        base_dir = BASE_DIR.resolve()

        for path, actual, predicted, probabilities in zip(image_paths, true_labels, predicted_labels, all_probabilities):
            image_path = Path(path).resolve()
            identifier = image_path.relative_to(base_dir).as_posix()
            expected_class = Path(identifier).parts[0]
            if expected_class != CLASS_NAMES[actual]:
                raise ValueError(f"Image/label mismatch for {identifier}: expected {expected_class}, received {CLASS_NAMES[actual]}")

            # Determine classification result
            if actual == 0 and predicted == 1:
                error_type = 'False Positive'
            elif actual == 1 and predicted == 0:
                error_type = 'False Negative'
            else:
                error_type = 'Correct'

            records.append({
                'Image Identifier': identifier,
                'Actual label': CLASS_NAMES[actual],
                'Actual Label ID': actual,
                'Predicted Label': CLASS_NAMES[predicted],
                'Predicted Label ID': predicted,
                'Prediction Probability': probabilities[predicted],
                'Authentic Probability': probabilities[0],
                'Counterfeit Probability': probabilities[1],
                'Error Type': error_type
            })

        prediction_details = pd.DataFrame(records)

    return metrics, matrix, report, prediction_details

def build_model(use_augmentation=False, use_dropout=False):
    layers = [
        tf.keras.layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        tf.keras.layers.Rescaling(1.0 / 255)
    ]

    # Transformations run during training only
    # Validation images remain unchanged
    if use_augmentation:
        layers.extend([
            tf.keras.layers.RandomRotation(0.05, seed=42),
            tf.keras.layers.RandomZoom(0.10, seed=43)
        ])

    # Same convolutional architecture
    layers.extend([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu')
    ])

    if use_dropout:
        layers.append(tf.keras.layers.Dropout(0.30, seed=44))
    layers.append(tf.keras.layers.Dense(2, activation='softmax'))

    network = tf.keras.Sequential(layers)
    network.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return network

# Brightness transformation
def adjust_brightness(dataset, factor):
    return dataset.map(lambda images, labels: (
        tf.clip_by_value(images*factor, 0.0, 255.0), labels), num_parallel_calls=tf.data.AUTOTUNE)

# Create Gaussian blur kernel
def create_gaussian_kernel(size, sigma):
    coordinates = (tf.range(size, dtype=tf.float32) - (size-1)/2.0)
    x, y = tf.meshgrid(coordinates, coordinates)

    kernel = tf.exp(-(x**2 + y**2)/(2.0 * sigma**2))
    kernel /= tf.reduce_sum(kernel)

    # Expand dimensions for RGB depthwise convolution
    kernel = kernel[:, :, tf.newaxis, tf.newaxis]
    kernel = tf.tile(kernel, [1,1,3,1])

    return kernel

# Apply Gaussian blur
def apply_blur(dataset, size, sigma):
    kernel = create_gaussian_kernel(size, sigma)
    pad = size//2

    def blur_batch(images, labels):
        padded_images = tf.pad(images, [[0,0], [pad, pad], [pad, pad], [0,0]], mode='REFLECT')

        blurred_images = tf.nn.depthwise_conv2d(padded_images, kernel, strides=[1,1,1,1], padding='VALID')

        return blurred_images, labels

    return dataset.map(blur_batch, num_parallel_calls=tf.data.AUTOTUNE)

def save_failure_analysis(predictions, base_dir, output_dir):
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)

    if predictions is None:
        raise ValueError("No prediction details were provided.")

    failures = predictions[predictions['Error Type'] != 'Correct'].copy()
    false_positive_dir = output_dir / 'false_positives'
    false_negative_dir = output_dir / 'false_negatives'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove previous failure images
    for folder in (false_positive_dir, false_negative_dir):
        if folder.exists():
            shutil.rmtree(folder)

    # Save prediction records
    predictions.to_csv(output_dir / 'validation_predictions.csv', index=False)
    failures.to_csv(output_dir / 'misclassified_images.csv', index=False)

    # Copy incorrectly classified images
    for _, failure in failures.iterrows():
        identifier = Path(failure['Image Identifier'])
        source = base_dir / identifier

        if failure['Error Type'] == 'False Positive':
            destination = false_positive_dir / identifier
        else:
            destination = false_negative_dir / identifier

        if not source.is_file():
            raise FileNotFoundError(f"Validation image not found: {source}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    return predictions, failures

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Set specific seed for reproducible initialization
    tf.keras.utils.set_random_seed(SEED)

    ## TASK 1
    # Load dataset
    if not BASE_DIR.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {BASE_DIR}')

    # Load 80% of the images for training, 20% for validation
    train_dataset, val_dataset = tf.keras.utils.image_dataset_from_directory(
        BASE_DIR,
        validation_split=0.2,
        subset="both",
        seed=SEED,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    # Confirm class names
    class_names = train_dataset.class_names
    print(f"Class names found: {class_names}")

    if class_names != CLASS_NAMES:
        raise ValueError(f'Unexpected class order: {class_names}')

    # Define CNN
    model = build_model()
    model.summary()

    history = model.fit(
        train_dataset,
        validation_data = val_dataset,
        epochs = NUM_EPOCHS,
        verbose = 1
    )

    # Evaluate baseline
    metrics, matrix, report, _ = evaluate_dataset(model, val_dataset, include_report=True)

    print('\nValidation Model Evaluation')
    print(f"Accuracy: {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"recall_score: {metrics['Recall']:.4f}")
    print(f"F1-Score: {metrics['F1']:.4f}")

    print('\nConfusion Matrix:')
    print(matrix)

    print("\nClassification Report:")
    print(report)

    # Plot train and validation accuracies vs Epochs
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history['accuracy'], label='Training Accuracy')
    ax.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax.set_title('Training and Validation Accuracy')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Accuracy')
    ax.legend()

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'task1_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    ## TASK 2
    combined_predictions = None

    # Keep the exact same training and validation images for every experiment
    # Caching also fixes batch order across runs
    experiment_train = train_dataset.cache()
    experiment_val = val_dataset.cache()

    # Fill caches before training.
    for _ in experiment_train:
        pass
    for _ in experiment_val:
        pass

    print('Labels: 0 = Authentic, 1 = Counterfeit')

    experiments = [
        ('Baseline', False, False),
        ('Augmentation', True, False),
        ('Dropout', False, True),
        ('Combined', True, True)
    ]

    rows = []
    matrices = {}
    selected_model = None

    for name, augmentation, dropout in experiments:
        print(f'\n========== {name} ==========')

        # Start each experiment with a fresh model and the same random seed
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        experiment_model = build_model(augmentation, dropout)

        experiment_model.fit(
            experiment_train,
            validation_data=experiment_val,
            epochs=NUM_EPOCHS,
            verbose=2
        )

        if name == 'Combined':
            metrics, matrix, _, combined_predictions = evaluate_dataset(
                experiment_model, experiment_val, image_paths=val_dataset.file_paths)
        else:
            metrics, matrix, _, _ = evaluate_dataset(experiment_model, experiment_val)

        rows.append({'Experiment': name, **metrics})
        matrices[name] = matrix
        if name == 'Combined':
            selected_model = experiment_model

    results = pd.DataFrame(rows).set_index('Experiment')

    print('\nTask 2: Performance Comparison')
    print(results.round(4).to_string())
    
    results.to_csv(RESULTS_DIR / 'task2_results.csv')

    # Plot results
    fig, ax = plt.subplots(figsize=(10, 5))
    results.plot.bar(ax=ax, ylim=(0, 1))
    ax.set_title('Detection Performance Improvement — Same Validation Set')
    ax.set_ylabel('Score')
    ax.set_xlabel('Experiment')
    ax.tick_params(axis='x', rotation=0)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'task2_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    max_value = max(matrix.max() for matrix in matrices.values())

    for ax, (name, matrix) in zip(axes, matrices.items()):
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max_value)
        ax.set_title(name)
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel('Predicted label')
        ax.set_ylabel('Actual label')

        for row in range(2):
            for col in range(2):
                ax.text(col, row, matrix[row, col],
                        ha='center', va='center', color='black')

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'task2_confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    selected_model.save(MODEL_PATH)
    print(f'Saved model to: {MODEL_PATH}')

    ## TASK 4:
    if combined_predictions is None:
        raise RuntimeError("Combined model predictions were not captured.")

    task4_output_dir = RESULTS_DIR / 'task4'

    task4_results, task4_failures = save_failure_analysis(combined_predictions, BASE_DIR, task4_output_dir)

    # Print summary of results
    print("\nTask 4: Failure Analysis")
    print(f"Validation images evaluated: {len(task4_results)}")
    print(f"Incorrect classifications: {len(task4_failures)}")
    print("False Positives:", (task4_failures['Error Type'] == 'False Positive').sum())
    print("False Negatives:", (task4_failures['Error Type'] == 'False Negative').sum())
    print(f"Results saved to: {task4_output_dir}")

    ## TASK 3
    # Experimental conditions
    conditions = {
        'Original': experiment_val,
        'Low Brightness': adjust_brightness(experiment_val, 0.7),
        'High Brightness': adjust_brightness(experiment_val, 1.3),
        'Mild Blur': apply_blur(experiment_val, 5, 1.0),
        "Strong Blur": apply_blur(experiment_val, 9, 2.0)
    }

    # Evaluate conditions
    task3_rows = []
    task3_matrices = {}

    for name, dataset in conditions.items():
        print(f'\n========== {name} ==========')

        metrics, matrix, _, _ = evaluate_dataset(selected_model, dataset)
        task3_rows.append({'Condition': name, **metrics})
        task3_matrices[name] = matrix

    # Display results
    task3_results = pd.DataFrame(task3_rows).set_index('Condition')
    print('\nTask 3: Robustness Results')
    print(task3_results.round(4).to_string())

    task3_results.to_csv(RESULTS_DIR / 'task3_results.csv')

    # Plot results
    fig, ax = plt.subplots(figsize=(11, 6))
    task3_results.plot.bar(ax=ax, ylim=(0, 1))
    ax.set_title('Robustness Analysis - Brightness and Blur')
    ax.set_xlabel('Image Condition')
    ax.set_ylabel('Classification Score')
    ax.tick_params(axis='x', rotation=0)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'task3_robustness_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.5))
    max_value = max(matrix.max() for matrix in task3_matrices.values())
    for ax, (name, matrix) in zip(axes, task3_matrices.items()):
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max_value)
        ax.set_title(name)
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        for row in range(2):
            for col in range(2):
                ax.text(col, row, matrix[row, col], ha='center', va='center', color='black')
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'task3_confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)

if __name__ == '__main__':
    main()