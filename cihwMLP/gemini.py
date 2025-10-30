
import math
import random
import csv
from typing import List, Tuple, Dict, Any, Set
import os

# --- Utility: Activation & Derivatives ---

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(output: float) -> float:
    return output * (1.0 - output)

def identity(x: float) -> float:
    return x

def identity_derivative(output: float) -> float:
    return 1.0

def softmax(outputs: List[float]) -> List[float]:
    max_out = max(outputs)
    exps = [math.exp(o - max_out) for o in outputs]
    sum_exps = sum(exps)
    return [e / (sum_exps + 1e-10) for e in exps]

# --- Network Builder ---

def create_network(num_inputs: int,
                   hidden_sizes: List[int],
                   num_outputs: int,
                   task_type: str = "classification",
                   weight_low: float = -0.5,
                   weight_high: float = 0.5,
                   rng: random.Random = None) -> Dict[str, Any]:
    rng = rng or random.Random()
    network = []
    input_size = num_inputs

    for size in hidden_sizes:
        layer = [{'weights': [rng.uniform(weight_low, weight_high) for _ in range(input_size + 1)],
                  'output': None, 'delta': None} for _ in range(size)]
        network.append(layer)
        input_size = size

    output_layer = [{'weights': [rng.uniform(weight_low, weight_high) for _ in range(input_size + 1)],
                     'output': None, 'delta': None} for _ in range(num_outputs)]
    network.append(output_layer)

    return {'layers': network, 'task_type': task_type, 'num_outputs': num_outputs}

# --- Forward Propagation ---

def activate(weights: List[float], inputs: List[float]) -> float:
    activation = weights[-1]
    for i in range(len(weights) - 1):
        activation += weights[i] * inputs[i]
    return activation

def forward_propagate(network_meta: Dict[str, Any], row: List[float]) -> List[float]:
    layers = network_meta['layers']
    task_type = network_meta['task_type']
    num_outputs = network_meta['num_outputs']

    inputs = list(row)

    for i, layer in enumerate(layers):
        new_inputs = []
        for neuron in layer:
            activation = activate(neuron['weights'], inputs)
            if i < len(layers) - 1:  # Hidden layers
                neuron['output'] = sigmoid(activation)
            else:  # Output layer
                if task_type == "classification" and num_outputs > 1:
                    # Raw activations for softmax
                    neuron['output_raw'] = activation
                elif task_type == "classification": # Binary classification
                    neuron['output'] = sigmoid(activation)
                else:  # Regression
                    neuron['output'] = identity(activation)
            new_inputs.append(neuron['output'] if 'output' in neuron else neuron['output_raw'])
        inputs = new_inputs
    
    # Apply softmax specifically after all raw output activations are computed
    if task_type == "classification" and num_outputs > 1:
        raw_activations = [neuron['output_raw'] for neuron in layers[-1]]
        softmax_outputs = softmax(raw_activations)
        for j, neuron in enumerate(layers[-1]):
            neuron['output'] = softmax_outputs[j]
        return softmax_outputs
    else:
        return [neuron['output'] for neuron in layers[-1]]

# --- Backward Propagation (Generalized Delta Rule) ---

def backward_propagate_error(network_meta: Dict[str, Any], expected: List[float]):
    layers = network_meta['layers']
    task_type = network_meta['task_type']
    num_outputs = network_meta['num_outputs']

    for i in reversed(range(len(layers))):
        layer = layers[i]
        if i == len(layers) - 1:  # Output layer
            for j, neuron in enumerate(layer):
                if task_type == "classification":
                    if num_outputs > 1:  # Multi-class (Softmax with Cross-Entropy)
                        neuron['delta'] = neuron['output'] - expected[j]
                    else:  # Binary classification (Sigmoid with Binary Cross-Entropy)
                        error = expected[j] - neuron['output']
                        neuron['delta'] = error * sigmoid_derivative(neuron['output'])
                else:  # Regression (Identity with MSE)
                    error = expected[j] - neuron['output']
                    neuron['delta'] = error * identity_derivative(neuron['output'])
        else:  # Hidden layers (always Sigmoid)
            for j, neuron in enumerate(layer):
                error = sum(next_neuron['weights'][j] * next_neuron['delta'] for next_neuron in layers[i + 1])
                neuron['delta'] = error * sigmoid_derivative(neuron['output'])

# --- Weight Update (+ Momentum) ---

def update_weights(network_meta: Dict[str, Any], row: List[float],
                   l_rate: float, momentum: float,
                   prev_updates: Dict[Tuple[int, int, Any], float]):
    layers = network_meta['layers']
    for i, layer in enumerate(layers):
        current_inputs = list(row) if i == 0 else [n['output'] for n in layers[i - 1]]
        for j, neuron in enumerate(layer):
            for k in range(len(current_inputs)):
                key = (i, j, k)
                delta = l_rate * neuron['delta'] * current_inputs[k]
                delta += momentum * prev_updates.get(key, 0.0)
                neuron['weights'][k] += delta
                prev_updates[key] = delta

            key_b = (i, j, 'bias')
            delta_b = l_rate * neuron['delta'] * 1.0
            delta_b += momentum * prev_updates.get(key_b, 0.0)
            neuron['weights'][-1] += delta_b
            prev_updates[key_b] = delta_b

# --- Metrics ---

def mse(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)

def mae(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)

def rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(mse(y_true, y_pred))

def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_y) ** 2 for t in y_true)
    return 1.0 - ss_res / (ss_tot + 1e-10) if ss_tot != 0.0 else (1.0 if ss_res == 0.0 else 0.0)

def confusion_matrix(y_true_cls: List[int], y_pred_cls: List[int], num_classes: int) -> List[List[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true_cls, y_pred_cls):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t][p] += 1
        # else: print(f"Warning: Class index out of bounds. True: {t}, Pred: {p}, Max Class: {num_classes-1}")
    return matrix

def accuracy_from_confusion(matrix: List[List[int]]) -> float:
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    total = sum(sum(row) for row in matrix)
    return correct / total if total != 0 else 0.0

# --- K-fold Split ---

def k_fold_split(X: List[List[float]], Y: List[List[float]], k: int, rng: random.Random) -> List[List[Tuple[List[float], List[float]]]]:
    data = list(zip(X, Y))
    rng.shuffle(data)
    folds = [[] for _ in range(k)]
    for idx, item in enumerate(data):
        folds[idx % k].append(item)
    return folds

# --- Train Loop ---

def train_network(network_meta: Dict[str, Any],
                   train_X: List[List[float]],
                   train_Y: List[List[float]],
                   l_rate: float,
                   momentum: float,
                   n_epoch: int):
    prev_updates = {}
    combined_train_data = list(zip(train_X, train_Y))
    for epoch in range(n_epoch):
        random.shuffle(combined_train_data)
        for x, y_true in combined_train_data:
            forward_propagate(network_meta, x)
            backward_propagate_error(network_meta, y_true)
            update_weights(network_meta, x, l_rate, momentum, prev_updates)

# --- Predict functions ---

def predict_class(network_meta: Dict[str, Any], row: List[float]) -> int:
    outputs = forward_propagate(network_meta, row)
    return outputs.index(max(outputs))

def predict_regression(network_meta: Dict[str, Any], row: List[float]) -> float:
    outputs = forward_propagate(network_meta, row)
    return outputs[0]

# --- Data Loaders ---

def load_flood_csv(filename: str) -> Tuple[List[List[float]], List[List[float]]]:
    X, Y = [], []
    try:
        with open(filename, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None) # Skip header
            for row in reader:
                clean_row = [v.strip() for v in row if v.strip()]
                if not clean_row: continue
                try:
                    float_row = [float(v) for v in clean_row]
                except ValueError: continue
                if len(float_row) < 2: continue
                X.append(float_row[:-1])
                Y.append([float_row[-1]])
    except FileNotFoundError:
        print(f"Error: Dataset '{filename}' not found. Please ensure it's in the same directory.")
        raise
    if not X:
        raise ValueError(f"No valid data found in '{filename}'.")
    return X, Y

def load_cross_pat(filename: str) -> Tuple[List[List[float]], List[List[int]]]:
    X, Y = [], []
    with open(filename, 'r') as f:
        current_input = None
        for line in f:
            line = line.strip()
            if not line or line.startswith('p'): continue
            parts = line.split()
            if current_input is None:
                current_input = [float(val) for val in parts]
            else:
                X.append(current_input)
                Y.append([int(val) for val in parts])
                current_input = None
    return X, Y

# --- Normalization Helpers ---

def min_max_normalize(data: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    if not data: return [], [], []
    n_features = len(data[0])
    mins = [float('inf')] * n_features
    maxs = [float('-inf')] * n_features

    for row in data:
        for i, v in enumerate(row):
            mins[i] = min(mins[i], v)
            maxs[i] = max(maxs[i], v)

    norm_data = []
    for row in data:
        norm_data.append([((v - mins[i]) / (maxs[i] - mins[i])) if (maxs[i] - mins[i]) != 0 else 0.0 for i, v in enumerate(row)])
    return norm_data, mins, maxs

def min_max_denormalize(value: float, vmin: float, vmax: float) -> float:
    return value * (vmax - vmin) + vmin

# --- Runner: Cross Validation for both tasks ---

def run_cross_validation_classification(
        X: List[List[float]],
        Y: List[List[int]],
        hidden_sizes: List[int],
        l_rate: float,
        momentum: float,
        n_epoch: int,
        n_folds: int,
        seed: int) -> Tuple[List[List[int]], float] | Tuple[None, None]:

    rng = random.Random(seed)
    if not X or not Y or not all(len(x) == len(X[0]) for x in X) or not all(len(y) == len(Y[0]) for y in Y):
        return None, None
    num_inputs = len(X[0])
    num_outputs = len(Y[0])
    if num_outputs == 0: return None, None

    folds = k_fold_split(X, Y, n_folds, rng)
    y_true_all_classes, y_pred_all_classes = [], []

    for f in range(n_folds):
        test_fold = folds[f]
        train_folds = [item for i, fold in enumerate(folds) if i != f for item in fold]
        if not train_folds or not test_fold: continue

        train_X, train_Y = zip(*train_folds)
        test_X, test_Y = zip(*test_fold)

        network = create_network(num_inputs, hidden_sizes, num_outputs, task_type="classification", rng=random.Random(seed + f))
        train_network(network, list(train_X), list(train_Y), l_rate, momentum, n_epoch)

        for x_test, y_true_test in zip(test_X, test_Y):
            predicted_class = predict_class(network, x_test)
            actual_class = y_true_test.index(max(y_true_test))
            y_true_all_classes.append(actual_class)
            y_pred_all_classes.append(predicted_class)
            
    if not y_true_all_classes: return None, None
    overall_confusion_matrix = confusion_matrix(y_true_all_classes, y_pred_all_classes, num_outputs)
    overall_accuracy = accuracy_from_confusion(overall_confusion_matrix)
    return overall_confusion_matrix, overall_accuracy

def run_cross_validation_regression(
        X: List[List[float]],
        Y: List[List[float]],
        hidden_sizes: List[int],
        l_rate: float,
        momentum: float,
        n_epoch: int,
        n_folds: int,
        seed: int,
        normalize: bool = True) -> Dict[str, float] | None:

    rng = random.Random(seed)
    if not X or not Y or not all(len(x) == len(X[0]) for x in X) or not all(len(y) == len(Y[0]) for y in Y):
        return None
    num_inputs = len(X[0])
    num_outputs = len(Y[0])
    if num_outputs == 0: return None

    X_norm, Y_norm = X, Y
    x_mins, x_maxs, y_mins, y_maxs = [], [], [], []

    if normalize:
        X_norm, x_mins, x_maxs = min_max_normalize(X)
        Y_norm, y_mins, y_maxs = min_max_normalize(Y)
    
    folds = k_fold_split(X_norm, Y_norm, n_folds, rng)
    preds_all, trues_all = [], []

    for f in range(n_folds):
        test_fold = folds[f]
        train_folds = [item for i, fold in enumerate(folds) if i != f for item in fold]
        if not train_folds or not test_fold: continue

        train_X, train_Y = zip(*train_folds)
        test_X, test_Y = zip(*test_fold)

        network = create_network(num_inputs, hidden_sizes, num_outputs, task_type="regression", rng=random.Random(seed + f))
        train_network(network, list(train_X), list(train_Y), l_rate, momentum, n_epoch)

        for x, y_norm_true in zip(test_X, test_Y):
            pred_norm = predict_regression(network, x)
            pred = min_max_denormalize(pred_norm, y_mins[0], y_maxs[0]) if normalize else pred_norm
            true = min_max_denormalize(y_norm_true[0], y_mins[0], y_maxs[0]) if normalize else y_norm_true[0]
            preds_all.append(pred)
            trues_all.append(true)

    if not trues_all: return None
    return {'MSE': mse(trues_all, preds_all),
            'RMSE': rmse(trues_all, preds_all),
            'MAE': mae(trues_all, preds_all),
            'R2': r2_score(trues_all, preds_all)}

# --- MAIN ---

def main():
    # ---------------------
    # CONFIG
    # ---------------------
    DATASET_CROSS = "cross.pat"
    DATASET_FLOOD = "flood.csv"

    # >>>>>>>>>>>>>>>>> Adjusted Hyperparameter Pools <<<<<<<<<<<<<<<<<
    HIDDEN_SIZES_POOL = [
        [4], [6], [8], [10], [12], [16], [20],
        [8,4], [10,5], [12,6], [16,8], [20,10],
        [10,8,4], [12,8,6] # Added more complex architectures
    ]
    LEARNING_RATE_POOL = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1] # Wider range
    MOMENTUM_POOL = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99] # Wider range, including higher momentum
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    EPOCHS = 200
    N_FOLDS = 10
    
    MAX_RANDOM_TRIALS = 50 # Increased trials for better chance of finding optimal
    SEED_MIN = 0
    SEED_MAX = 10000 

    best_classification_acc = -1.0
    best_classification_setting = None 

    best_regression_rmse = float('inf') 
    best_regression_setting = None 

    try:
        X_cls, Y_cls = load_cross_pat(DATASET_CROSS)
        # Normalize classification inputs too, often beneficial
        X_cls, _, _ = min_max_normalize(X_cls) 
        print(f"Loaded {DATASET_CROSS}: {len(X_cls)} samples, {len(X_cls[0])} features, {len(Y_cls[0])} output classes")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading {DATASET_CROSS}: {e}. Exiting.")
        return 

    try:
        X_reg, Y_reg = load_flood_csv(DATASET_FLOOD)
        print(f"Loaded {DATASET_FLOOD}: {len(X_reg)} samples, {len(X_reg[0])} features, output dimension={len(Y_reg[0])}")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading {DATASET_FLOOD}: {e}. Exiting.")
        return 

    tested_combinations: Set[Tuple[Tuple[int, ...], float, float, int]] = set()
    
    trial_num = 0
    while trial_num < MAX_RANDOM_TRIALS:
        unique_found = False
        attempt_count = 0
        max_attempts_to_find_unique = 10000 

        while not unique_found and attempt_count < max_attempts_to_find_unique:
            temp_hs = random.choice(HIDDEN_SIZES_POOL)
            temp_lr = random.choice(LEARNING_RATE_POOL)
            temp_mom = random.choice(MOMENTUM_POOL)
            temp_seed = random.randint(SEED_MIN, SEED_MAX) 

            combination = (tuple(temp_hs), temp_lr, temp_mom, temp_seed) 

            if combination not in tested_combinations:
                unique_found = True
                tested_combinations.add(combination)
                hs, lr, mom, current_seed = temp_hs, temp_lr, temp_mom, temp_seed
            else:
                attempt_count += 1

        if not unique_found:
            print(f"\n  Warning: Could not find {MAX_RANDOM_TRIALS - trial_num} more unique combinations after {max_attempts_to_find_unique} attempts. Stopping overall trials early.")
            break 

        trial_num += 1 

        print(f"\n--- Overall Trial {trial_num}/{MAX_RANDOM_TRIALS} ---")
        print(f"  Testing with: Hidden={hs} | lr={lr} | momentum={mom} | seed={current_seed}")

        # --- RUN CLASSIFICATION FOR cross.pat ---
        print(f"  > Running Classification for {DATASET_CROSS}...")
        cm_cls, acc_cls = run_cross_validation_classification(
            X_cls, Y_cls, hidden_sizes=hs, l_rate=lr, momentum=mom, 
            n_epoch=EPOCHS, n_folds=N_FOLDS, seed=current_seed 
        )
        
        if cm_cls is not None:
            print(f"    Confusion Matrix ({DATASET_CROSS}):")
            for r in cm_cls:
                print(f"      {r}") 
            print(f"    Accuracy ({DATASET_CROSS}) = {acc_cls:.4f}")
            
            if acc_cls > best_classification_acc:
                best_classification_acc = acc_cls
                best_classification_setting = (hs, lr, mom, current_seed, cm_cls)
        else:
            print(f"    Skipping {DATASET_CROSS} for this trial due to data/config error during cross-validation.")
            
        # --- RUN REGRESSION FOR flood.csv ---
        print(f"  > Running Regression for {DATASET_FLOOD}...")
        metrics_reg = run_cross_validation_regression(
            X_reg, Y_reg, hidden_sizes=hs, l_rate=lr, momentum=mom, 
            n_epoch=EPOCHS, n_folds=N_FOLDS, seed=current_seed, normalize=True 
        )
        
        if metrics_reg is not None:
            for k, v in metrics_reg.items():
                print(f"    {k} ({DATASET_FLOOD}) = {v:.6f}") 
            
            if metrics_reg["RMSE"] < best_regression_rmse:
                best_regression_rmse = metrics_reg["RMSE"]
                best_regression_setting = (hs, lr, mom, current_seed, metrics_reg)
        else:
            print(f"    Skipping {DATASET_FLOOD} for this trial due to data/config error during cross-validation.")

    # --- Display Overall Best Results ---
    print("\n" + "="*50)
    print("========== OVERALL BEST CLASSIFICATION RESULT ==========")
    print("="*50)
    if best_classification_setting:
        hs, lr, mom, seed, cm = best_classification_setting
        print(f"Dataset: {DATASET_CROSS}")
        print(f"Hyperparameters: Hidden Layers={hs}, Learning Rate={lr}, Momentum={mom}, Seed={seed}")
        print("Confusion Matrix:")
        for r in cm:
            print(f"  {r}")
        print(f"Best Accuracy = {best_classification_acc:.4f}")
    else:
        print("NO VALID CLASSIFICATION RESULT FOUND.")

    print("\n" + "="*50)
    print("========== OVERALL BEST REGRESSION RESULT ==========")
    print("="*50)
    if best_regression_setting:
        hs, lr, mom, seed, metrics = best_regression_setting
        print(f"Dataset: {DATASET_FLOOD}")
        print(f"Hyperparameters: Hidden Layers={hs}, Learning Rate={lr}, Momentum={mom}, Seed={seed}")
        for k, v in metrics.items():
            print(f"{k} = {v:.6f}")
    else:
        print("NO VALID REGRESSION RESULT FOUND.")


if __name__ == "__main__":
    main()
