# =============================================================
# Artificial Neural Network - Backpropagation from Scratch
# =============================================================
# Author      : Mahmut Poyraz
# Student ID  : 230206007
# Course      : Artificial Neural Networks - Final Project
# Dataset     : UCI Iris Dataset
# Description : A single hidden layer ANN trained using the
#               backpropagation algorithm. No ML libraries used.
# =============================================================
#
# Network Parameters (derived from Student ID: 230206007):
#   Digit sum : 2+3+0+2+0+6+0+0+7 = 20
#   Hidden neurons: 8 + (20 mod 8) = 8 + 4 = 12
#   Weight scale  : last two digits = 07 → 0.07
#   Initial weights: random(0,1) × 0.07
#
# Architecture: 4 → 12 → 3
#   Input  : 4 features (sepal/petal length & width)
#   Hidden : 12 neurons with sigmoid activation
#   Output : 3 neurons (one per class)
# =============================================================

import math
import random
import urllib.request

# ─────────────────────────────────────────────────────────────
# HYPERPARAMETERS & NETWORK CONFIGURATION
# ─────────────────────────────────────────────────────────────

STUDENT_ID      = "230206007"
DIGIT_SUM       = sum(int(d) for d in STUDENT_ID)   # 20
HIDDEN_SIZE     = 8 + (DIGIT_SUM % 8)               # 12
LAST_TWO_DIGITS = int(STUDENT_ID[-2:])              # 07
WEIGHT_SCALE    = LAST_TWO_DIGITS / 100.0           # 0.07

INPUT_SIZE      = 4     # Number of input features
OUTPUT_SIZE     = 3     # Number of output classes
LEARNING_RATE   = 0.1   # Step size for gradient descent
EPOCHS          = 1000  # Total training iterations
RANDOM_SEED     = 42    # For reproducibility

# Class label mapping using one-hot encoding.
# One-hot encoding represents each class as a binary vector,
# avoiding any implied ordering between classes.
CLASS_MAP = {
    "Iris-setosa":     [1, 0, 0],
    "Iris-versicolor": [0, 1, 0],
    "Iris-virginica":  [0, 0, 1],
}

CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# ─────────────────────────────────────────────────────────────
# ACTIVATION FUNCTION
# ─────────────────────────────────────────────────────────────

def sigmoid(x):
    """
    Sigmoid activation function: f(x) = 1 / (1 + e^-x)

    Maps any real number to the range (0, 1).
    Used in both hidden and output layers.

    Clipping is applied to prevent overflow in math.exp()
    when x is very large or very small.
    """
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_derivative(s):
    """
    Derivative of the sigmoid function.

    Given s = sigmoid(x), the derivative with respect to x is:
        f'(x) = s * (1 - s)

    This elegant form means we only need the output value (s),
    not the original input (x), making backpropagation efficient.

    Args:
        s: The sigmoid output value (not the raw input)
    """
    return s * (1.0 - s)

# ─────────────────────────────────────────────────────────────
# WEIGHT INITIALIZATION
# ─────────────────────────────────────────────────────────────

def initialize_weights(rows, cols):
    """
    Initialize a weight matrix with small random values.

    Formula (from student ID): w_ij = random(0,1) × 0.07

    Small initial weights are important because:
    - Large weights push sigmoid into saturation zones
    - In saturation zones, gradients become nearly zero
    - Zero gradients mean the network stops learning (vanishing gradient)

    Args:
        rows: Number of input neurons
        cols: Number of output neurons
    Returns:
        2D list of shape [rows][cols]
    """
    return [
        [random.random() * WEIGHT_SCALE for _ in range(cols)]
        for _ in range(rows)
    ]


def initialize_bias(size):
    """
    Initialize bias vector with small random values.

    Biases allow neurons to activate even when all inputs are zero,
    giving the network more flexibility to fit the data.

    Args:
        size: Number of neurons in the layer
    Returns:
        1D list of length size
    """
    return [random.random() * WEIGHT_SCALE for _ in range(size)]

# ─────────────────────────────────────────────────────────────
# FORWARD PASS
# ─────────────────────────────────────────────────────────────

def forward_pass(X, W1, b1, W2, b2):
    """
    Compute the forward pass through the network.

    For each layer:
        z = sum(x_i * w_ij) + b_j   (weighted sum + bias)
        a = sigmoid(z)               (apply activation)

    Layer 1 (Input → Hidden):
        z1_j = sum over i of (X[i] * W1[i][j]) + b1[j]
        a1_j = sigmoid(z1_j)

    Layer 2 (Hidden → Output):
        z2_k = sum over j of (a1[j] * W2[j][k]) + b2[k]
        a2_k = sigmoid(z2_k)

    Args:
        X  : Input feature vector [x1, x2, x3, x4]
        W1 : Weight matrix (Input → Hidden), shape [4][12]
        b1 : Bias vector (Hidden layer), shape [12]
        W2 : Weight matrix (Hidden → Output), shape [12][3]
        b2 : Bias vector (Output layer), shape [3]

    Returns:
        a1 : Hidden layer activations, shape [12]
        a2 : Output layer activations, shape [3]
    """
    # Hidden layer computation
    z1 = [
        sum(X[i] * W1[i][j] for i in range(INPUT_SIZE)) + b1[j]
        for j in range(HIDDEN_SIZE)
    ]
    a1 = [sigmoid(z) for z in z1]

    # Output layer computation
    z2 = [
        sum(a1[j] * W2[j][k] for j in range(HIDDEN_SIZE)) + b2[k]
        for k in range(OUTPUT_SIZE)
    ]
    a2 = [sigmoid(z) for z in z2]

    return a1, a2

# ─────────────────────────────────────────────────────────────
# BACKPROPAGATION
# ─────────────────────────────────────────────────────────────

def backpropagation(X, Y, a1, a2, W1, b1, W2, b2):
    """
    Update weights using the backpropagation algorithm.

    Backpropagation applies the chain rule of calculus to compute
    how much each weight contributed to the total error, then
    adjusts each weight to reduce that error.

    Loss function (Mean Squared Error):
        E = 0.5 * sum_k((a2_k - Y_k)^2)

    Step 1 - Output layer error (delta2):
        delta2_k = (a2_k - Y_k) * sigmoid'(a2_k)
        
        This is the gradient of the loss with respect to z2_k.
        It tells us: "how wrong is the output, and in which direction?"

    Step 2 - Hidden layer error (delta1):
        delta1_j = [sum_k(delta2_k * W2[j][k])] * sigmoid'(a1[j])
        
        The error is propagated backward through W2.
        The chain rule connects the output error to the hidden layer.

    Step 3 - Update output weights (W2, b2):
        W2[j][k] -= learning_rate * delta2[k] * a1[j]
        b2[k]    -= learning_rate * delta2[k]

    Step 4 - Update hidden weights (W1, b1):
        W1[i][j] -= learning_rate * delta1[j] * X[i]
        b1[j]    -= learning_rate * delta1[j]

    Args:
        X  : Input vector
        Y  : Target (one-hot) vector
        a1 : Hidden layer activations from forward pass
        a2 : Output layer activations from forward pass
        W1, b1, W2, b2: Weight matrices and bias vectors (modified in place)

    Returns:
        sample_loss: Squared error for this training sample
    """
    # ── Step 1: Compute output layer delta ──────────────────
    delta2 = [
        (a2[k] - Y[k]) * sigmoid_derivative(a2[k])
        for k in range(OUTPUT_SIZE)
    ]

    # ── Step 2: Propagate error to hidden layer ──────────────
    delta1 = [
        sum(delta2[k] * W2[j][k] for k in range(OUTPUT_SIZE))
        * sigmoid_derivative(a1[j])
        for j in range(HIDDEN_SIZE)
    ]

    # ── Step 3: Update W2 and b2 ─────────────────────────────
    for j in range(HIDDEN_SIZE):
        for k in range(OUTPUT_SIZE):
            W2[j][k] -= LEARNING_RATE * delta2[k] * a1[j]
    for k in range(OUTPUT_SIZE):
        b2[k] -= LEARNING_RATE * delta2[k]

    # ── Step 4: Update W1 and b1 ─────────────────────────────
    for i in range(INPUT_SIZE):
        for j in range(HIDDEN_SIZE):
            W1[i][j] -= LEARNING_RATE * delta1[j] * X[i]
    for j in range(HIDDEN_SIZE):
        b1[j] -= LEARNING_RATE * delta1[j]

    # Return the squared error for this sample
    sample_loss = sum((a2[k] - Y[k]) ** 2 for k in range(OUTPUT_SIZE))
    return sample_loss

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────

def load_dataset():
    """
    Load the UCI Iris dataset.

    Attempts to download from UCI repository first.
    Falls back to a local 'iris.data' file if download fails.

    The dataset contains 150 samples with 4 features each:
        - sepal length (cm)
        - sepal width  (cm)
        - petal length (cm)
        - petal width  (cm)

    Returns:
        X_list: List of feature vectors, shape [150][4]
        Y_list: List of one-hot target vectors, shape [150][3]

    Raises:
        RuntimeError: If neither download nor local file succeeds
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

    try:
        response = urllib.request.urlopen(url, timeout=10)
        lines = response.read().decode("utf-8").strip().split("\n")
        print("    Dataset downloaded from UCI repository.")
    except Exception:
        try:
            with open("iris.data", "r") as f:
                lines = f.read().strip().split("\n")
            print("    Dataset loaded from local file.")
        except FileNotFoundError:
            raise RuntimeError(
                "Could not load dataset.\n"
                "Please place 'iris.data' in the same directory as this script.\n"
                "Download: https://archive.ics.uci.edu/dataset/53/iris"
            )

    X_list, Y_list = [], []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 5:
            continue
        features = [float(p) for p in parts[:4]]
        label    = CLASS_MAP[parts[4]]
        X_list.append(features)
        Y_list.append(label)

    return X_list, Y_list

# ─────────────────────────────────────────────────────────────
# DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────

def normalize(X_list):
    """
    Apply Min-Max normalization to scale all features to [0, 1].

    Formula: x_normalized = (x - x_min) / (x_max - x_min)

    Normalization is critical for neural networks because:
    - Features on different scales cause uneven gradient updates
    - Large-valued features dominate the learning process
    - Small-valued features are effectively ignored
    - With normalization, all features contribute equally

    Args:
        X_list: Raw feature vectors
    Returns:
        Normalized feature vectors in range [0, 1]
    """
    mins = [min(row[i] for row in X_list) for i in range(INPUT_SIZE)]
    maxs = [max(row[i] for row in X_list) for i in range(INPUT_SIZE)]

    return [
        [
            (row[i] - mins[i]) / (maxs[i] - mins[i])
            if maxs[i] != mins[i] else 0.0
            for i in range(INPUT_SIZE)
        ]
        for row in X_list
    ]

# ─────────────────────────────────────────────────────────────
# PREDICTION & EVALUATION
# ─────────────────────────────────────────────────────────────

def predict(X, W1, b1, W2, b2):
    """
    Predict the class index for a single input sample.

    The predicted class is the output neuron with the highest
    activation value (argmax of the output layer).

    Args:
        X: Input feature vector
    Returns:
        Index of the predicted class (0, 1, or 2)
    """
    _, a2 = forward_pass(X, W1, b1, W2, b2)
    return a2.index(max(a2))


def compute_accuracy(X_list, Y_list, W1, b1, W2, b2):
    """
    Compute classification accuracy over the entire dataset.

    Accuracy = (number of correct predictions) / (total samples) × 100

    Args:
        X_list: List of input vectors
        Y_list: List of one-hot target vectors
    Returns:
        Accuracy as a percentage (0.0 to 100.0)
    """
    correct = sum(
        1 for X, Y in zip(X_list, Y_list)
        if predict(X, W1, b1, W2, b2) == Y.index(max(Y))
    )
    return correct / len(X_list) * 100.0

# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def train(X_list, Y_list, W1, b1, W2, b2):
    """
    Train the network using online (stochastic) gradient descent.

    In online learning, weights are updated after each individual
    sample (not after the full batch). This often converges faster
    on small datasets like Iris.

    Args:
        X_list, Y_list: Training data
        W1, b1, W2, b2: Network parameters (modified in place)

    Returns:
        history: List of (epoch, avg_loss, accuracy) tuples
    """
    n = len(X_list)
    history = []

    print(f"\n{'Epoch':>8} | {'Avg Loss':>10} | {'Accuracy':>10}")
    print("-" * 36)

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0

        for X, Y in zip(X_list, Y_list):
            a1, a2     = forward_pass(X, W1, b1, W2, b2)
            total_loss += backpropagation(X, Y, a1, a2, W1, b1, W2, b2)

        avg_loss = total_loss / n

        # Calculate accuracy only every 50 epochs for speed
        if epoch % 50 == 0 or epoch == 1:
            accuracy = compute_accuracy(X_list, Y_list, W1, b1, W2, b2)
        else:
            accuracy = history[-1][2] if history else 0.0

        history.append((epoch, avg_loss, accuracy))

        if epoch % 500 == 0 or epoch == 1:
            print(f"{epoch:>8} | {avg_loss:>10.6f} | {accuracy:>9.2f}%")
        with open("training_log.txt", "w") as f:
            f.write("epoch,avg_loss,accuracy\n")
            for epoch, loss, acc in history:
                f.write(f"{epoch},{loss:.6f},{acc:.4f}\n")
        print("\n    Training log saved to 'training_log.txt'")



    # Save weights
        import json
        weights = {
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2
        }
        with open("weights.json", "w") as f:
            json.dump(weights, f)
        print("    Weights saved to 'weights.json'")
    return history

# ─────────────────────────────────────────────────────────────
# RESULTS & REPORTING
# ─────────────────────────────────────────────────────────────

def print_results(X_list, Y_list, W1, b1, W2, b2, history):
    """
    Print final evaluation results and sample predictions.

    Args:
        X_list, Y_list: Dataset
        W1, b1, W2, b2: Trained network parameters
        history: Training history from train()
    """
    final_acc = compute_accuracy(X_list, Y_list, W1, b1, W2, b2)
    final_loss = history[-1][1]

    print("\n" + "=" * 55)
    print("  FINAL RESULTS")
    print("=" * 55)
    print(f"  Accuracy  : {final_acc:.2f}%")
    print(f"  Final Loss: {final_loss:.6f}")
    print(f"  Correct   : {int(final_acc * len(X_list) / 100)} / {len(X_list)}")
    print("=" * 55)

    # Sample predictions
    print(f"\n  {'Ground Truth':<20} {'Prediction':<20} {'Correct?'}")
    print("  " + "-" * 52)
    for i in range(15):
        true_idx = Y_list[i].index(max(Y_list[i]))
        pred_idx = predict(X_list[i], W1, b1, W2, b2)
        status   = "✓" if true_idx == pred_idx else "✗"
        print(f"  {CLASS_NAMES[true_idx]:<20} {CLASS_NAMES[pred_idx]:<20} {status}")

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    """
    Main execution pipeline:
        1. Display network configuration
        2. Load and preprocess the Iris dataset
        3. Initialize weights
        4. Train using backpropagation
        5. Evaluate and report results
    """
    random.seed(RANDOM_SEED)

    # ── Configuration Summary ────────────────────────────────
    print("=" * 55)
    print("  Artificial Neural Network — Backpropagation")
    print("=" * 55)
    print(f"  Student ID    : {STUDENT_ID}")
    print(f"  Digit Sum     : {DIGIT_SUM}")
    print(f"  Hidden Neurons: {HIDDEN_SIZE}  (8 + {DIGIT_SUM} mod 8)")
    print(f"  Weight Scale  : {WEIGHT_SCALE}  (last two digits / 100)")
    print(f"  Architecture  : {INPUT_SIZE} → {HIDDEN_SIZE} → {OUTPUT_SIZE}")
    print(f"  Learning Rate : {LEARNING_RATE}")
    print(f"  Epochs        : {EPOCHS}")
    print("=" * 55)

    # ── Step 1: Load Dataset ─────────────────────────────────
    print("\n[1/4] Loading dataset...")
    X_list, Y_list = load_dataset()
    print(f"      {len(X_list)} samples loaded.")

    # ── Step 2: Preprocess ───────────────────────────────────
    print("\n[2/4] Normalizing features (Min-Max)...")
    X_list = normalize(X_list)

    # Shuffle dataset for unbiased training
    data = list(zip(X_list, Y_list))
    random.shuffle(data)
    X_list, Y_list = zip(*data)
    X_list = list(X_list)
    Y_list = list(Y_list)
    print("      Features normalized to [0, 1].")
    print("      Dataset shuffled.")

    # ── Step 3: Initialize Weights ───────────────────────────
    print("\n[3/4] Initializing weights...")
    W1 = initialize_weights(INPUT_SIZE, HIDDEN_SIZE)
    b1 = initialize_bias(HIDDEN_SIZE)
    W2 = initialize_weights(HIDDEN_SIZE, OUTPUT_SIZE)
    b2 = initialize_bias(OUTPUT_SIZE)
    print(f"      W1: {INPUT_SIZE}×{HIDDEN_SIZE}, W2: {HIDDEN_SIZE}×{OUTPUT_SIZE}")

    # ── Step 4: Train ────────────────────────────────────────
    print("\n[4/4] Training started...\n")
    history = train(X_list, Y_list, W1, b1, W2, b2)

    # ── Results ──────────────────────────────────────────────
    print_results(X_list, Y_list, W1, b1, W2, b2, history)
    print("\nDone.")


if __name__ == "__main__":
    main()