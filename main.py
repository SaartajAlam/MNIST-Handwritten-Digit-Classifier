import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
from scipy.ndimage import zoom
import seaborn as sns
import struct
import time
import os

"""
DATA LOADING
"""

# Load MNIST images and return numpy array of shape (num_images, rows, cols)
def load_mnist_images(file):
    with open(file, 'rb') as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16));
        images = np.frombuffer(f.read(), dtype = np.uint8)
        images = images.reshape(num, rows, cols)
    return images

#Load MNIST labels and return numpy array of shape (num_labels,)
def load_mnist_labels(file):
    with open(file, 'rb') as f:
        _, num = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype = np.uint8)
    return labels


# Locate MNIST data files within directory
def find_file(base_path, file):
    if os.path.isfile(base_path + file):
        return base_path + file
    
    raise FileNotFoundError(f"Can't find file named: {file}")

"""
Load complete MNIST dataset and return images and labels 
for both the training set and testing set
"""
def load_mnist_data():
    try:
        train_img_path = find_file('mnist_data/', 'train-images.idx3-ubyte')
        train_label_path = find_file('mnist_data/', 'train-labels.idx1-ubyte')
        test_img_path = find_file('mnist_data/', 't10k-images.idx3-ubyte')
        test_label_path = find_file('mnist_data/', 't10k-labels.idx1-ubyte')
        
        train_images = load_mnist_images(train_img_path)
        train_labels = load_mnist_labels(train_label_path)
        test_images = load_mnist_images(test_img_path)
        test_labels = load_mnist_labels(test_label_path)
        
        return train_images, train_labels, test_images, test_labels
    
    except Exception as e:
        print(e)
"""
PREPROCESSING
"""

"""
Center and normalize a single digit image.
Find and crop the digit to its bounding box, resize to 20x20
center on a new 28x28 canvas
"""
def preprocess_image(img):
    rows = np.any(img > 30, axis = 1)
    cols = np.any(img > 30, axis = 0)
    
    if not np.any(rows) or not np.any(cols):
        return img

    # Find bounding box
    rMin, rMax = np.where(rows)[0][[0, -1]]
    cMin, cMax = np.where(cols)[0][[0, -1]]
    
    cropped = img[rMin:rMax+1, cMin:cMax + 1]
    
    max_dim = max(cropped.shape)
    
    scale = 20.0 / max_dim
    
    new_shape = (int(cropped.shape[0] * scale), int(cropped.shape[1] * scale))
    if new_shape[0] > 0 and new_shape[1] > 0:
        resized = zoom(cropped, (new_shape[0]/cropped.shape[0],
                                 new_shape[1]/cropped.shape[1]), order = 1)
    else:
        resized = cropped    
        
    # Center the resized digit in a 28x28 array
    res = np.zeros((28, 28), dtype = np.uint8)
    xOffset = (28 - resized.shape[1]) // 2
    yOffset = (28 - resized.shape[0]) // 2
    res[yOffset:yOffset+resized.shape[0],
        xOffset:xOffset+resized.shape[1]] = resized
    
    return res

# Preprocess an entire dataset of images
def preprocess_dataset(images):
    print(f"Preprocessing {len(images)} images")
    preprocessed = np.array([preprocess_image(image) for image in images])
    return preprocessed

"""
EXTRACT FEATURES
"""

# Extract Histogram of Oriented Graidents (HOG) functions
def extract_hog_features(img):
    features = hog(img, orientations=9, pixels_per_cell=(7, 7),
                   cells_per_block=(2, 2), visualize=False)
    return features

# Extract geometric moments over a circular region
def extract_geometric_moments(img, radius = 14):
    center = (img.shape[0] // 2, img.shape[1] // 2)
    y, x = np.indices(img.shape)
    
    mask = (x - center[1]) ** 2 + (y - center[0]) ** 2 <= radius ** 2
    
    moments = []
    
    # Moments up to order 4
    for i in range(5):
        for j in range(5):
            if (i + j) <= 4:
                x_masked = x[mask]
                y_masked = y[mask]
                img_masked = img[mask]
                
                # Compute moment
                moment = np.sum(img_masked * (x_masked ** i) * (y_masked ** j))
                moments.append(moment)
    
    return np.array(moments)

# Extract Local Binary Pattern (features)
def extract_lbp_features(img):
    radius = 2
    n_points = 8 * radius
    
    lbp = local_binary_pattern(img, n_points, radius, method = 'uniform')
    
    hist, _ = np.histogram(lbp.ravel(), bins = n_points + 2,
                           range = (0, n_points + 2), density = True)
    return hist

# Extract downsampled pixel intensities
def extract_pixel_features(img):
    downsampled = zoom(img, 0.5, order=1)
    return downsampled.flatten() / 255.0

# Extract all four feature types and concatenate them together
def extract_all_features(img):
    hog_features = extract_hog_features(img)
    geometric_feat = extract_geometric_moments(img)
    lbp_feat = extract_lbp_features(img)
    pixel_feat = extract_pixel_features(img)
    
    features = np.concatenate([hog_features, geometric_feat, lbp_feat,
                               pixel_feat])
    return features

# Extract features from an entire dataset of images
def extract_from_dataset(images):
    num_samples = len(images)
    print(f'Extracting features from {num_samples} images')
    
    temp_feature_list = []
    for i, image in enumerate(images):
        if i % 1000 == 0:
            print(f"Progress: {i}/{num_samples}")
        features = extract_all_features(image)
        temp_feature_list.append(features)
    
    print(f"Progress: {num_samples}/{num_samples}")

    features_array = np.array(temp_feature_list)
    return features_array
        
    
    
"""
CLASSIFICATION
"""

# Train a Random Forest Classifier on the extracted features
# x_train: Feature Matrix
# y_train: Training labels
def train_classifier(x_train, y_train):
    print('\n' + '==============================')
    print("Training Classifier ... ")
    print('==============================')
    
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    
    forest = RandomForestClassifier(
        n_estimators=100,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    start_time = time.time()
    forest.fit(x_train_scaled, y_train)
    train_time = time.time() - start_time
    
    print(f"Training time: {train_time:.2f} seconds")
    
    return forest, scaler

# Make predictions on test data
def predict(forest, scaler, x_test):
    x_test_scaled = scaler.transform(x_test)
    predictions = forest.predict(x_test_scaled)
    return predictions

"""
EVALUATION
"""

# Evaluate the trained model on the test set
def evaluate_model(forest, scaler, x_test, y_test):
    print('\n' + '==============================')
    print('Evaluating Model')
    print('==============================')
    
    y_pred = predict(forest, scaler, x_test)
    
    overall_accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {overall_accuracy*100:.2f}%")
    
    print('\nAccuracy Per Class:')
    print('------------------------------')
    for digit in range(10):
        mask = y_test == digit
        class_accuracy = accuracy_score(y_test[mask], y_pred[mask])
        print(f"Score for {digit}: {class_accuracy*100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    confusion = confusion_matrix(y_test, y_pred)
    return overall_accuracy, confusion, y_pred

# Plot the confusion matrix and save it in local directory
def plot_confusion_matrix(confusion):
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix', fontsize=16)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    plt.savefig('confusion-matrix.png', dpi=300, bbox_inches='tight')
    print('Confusion Matrix saved')
    plt.close()

# Plot the sample predictions and save it in local directory
def plot_sample_predictions(images, y_true, y_pred):
    _, axes = plt.subplots(4, 5, figsize=(12,10))
    axes = axes.ravel()
    
    correct = np.where(y_true == y_pred)[0]
    incorrect = np.where(y_true != y_pred)[0]
    
    indices = np.concatenate([correct[:10], incorrect[:10]])
    
    for i, index in enumerate(indices):
        axes[i].imshow(images[index], cmap='gray')
        if y_true[index] == y_pred[index]:
            color = 'green'
        else:
            color = 'red'
        axes[i].set_title(f'True: {y_true[index]}, Pred: {y_pred[index]}',
                          color = color, fontsize=12)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('sample-predictions.png', dpi=300, bbox_inches='tight')
    print('Sample Predictions saved')
    plt.close()
    
# Perform 5-fold cross_validation on data
def cross_validate(x, y, n_folds=5):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    clf = RandomForestClassifier(
        n_estimators=100, 
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    cross_val_scores = cross_val_score(clf, x_scaled, y, cv=n_folds,
                                        scoring='accuracy', verbose=1)
    print(f"\nCross-Validation scores: {cross_val_scores}")
    print(f"Mean Accuracy {cross_val_scores.mean()*100:.2f}% (+/-) {cross_val_scores.std()*200:.2f}%")



"""
MAIN
"""

def main():
    # Load data
    train_images, train_labels, test_images, test_labels = load_mnist_data()
    
    # Preprocess all images
    train_images_preprocess = preprocess_dataset(train_images)
    test_images_preprocess = preprocess_dataset(test_images)
    
    # Visualization of preprocessed images
    _, axes = plt.subplots(2, 5, figsize=(12,5))
    for i in range(5):
        axes[0, i].imshow(train_images_preprocess[i], cmap='gray')
        axes[0, i].set_title(f'Original: {train_labels[i]}')
        axes[0, i].axis('off')
        axes[1, i].imshow(train_images_preprocess[i], cmap='gray')
        axes[1, i].set_title('Preprocessed')
        axes[1, i].axis('off')
    plt.tight_layout()
    plt.savefig('preprocessed.png', dpi = 300)
    print('Preprocessed File Created')
    plt.close()
    
    # Extract features from all images
    x_train = extract_from_dataset(train_images_preprocess)
    x_test = extract_from_dataset(test_images_preprocess)
    
    # Train model on the training set
    forest, scaler = train_classifier(x_train, train_labels)
    
    # Evaluate the model on the test set
    overall_accuracy, confusion, y_pred = evaluate_model(forest, scaler, x_test, test_labels)
    
    # Generate visualizations
    plot_confusion_matrix(confusion)
    plot_sample_predictions(test_images_preprocess, test_labels, y_pred)
    
    # Perform cross-validation on a random subset on the data
    cv_subset = np.random.choice(len(x_train), 10000, replace=False)
    cross_validate(x_train[cv_subset], train_labels[cv_subset])
    
    print('\n' + "=======================================")
    print(f'Final Test Accuracy: {overall_accuracy*100:.2f}%')
    
if __name__ == "__main__":
    main()
    