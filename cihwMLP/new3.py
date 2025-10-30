import math
import random
import csv
import os
from typing import List, Tuple, Dict, Any, Set

# --- Utility: Activation & Derivatives ---

def sigmoid(x: float) -> float:
    """Sigmoid activation function."""
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(output: float) -> float:
    """Derivative of sigmoid function."""
    return output * (1.0 - output)

def identity(x: float) -> float:
    """Identity activation function (for regression output layer)."""
    return x

def identity_derivative(output: float) -> float:
    """Derivative of identity function."""
    return 1.0

def softmax(outputs: List[float]) -> List[float]:
    """Softmax activation function."""
    max_out = max(outputs)
    exps = [math.exp(o - max_out) for o in outputs]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps] if sum_exps != 0 else [0.0] * len(outputs)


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

    # Hidden layers
    for size in hidden_sizes:
        layer = []
        for _ in range(size):
            weights = [rng.uniform(weight_low, weight_high) for _ in range(input_size + 1)]
            layer.append({'weights': weights, 'output': None, 'delta': None})
        network.append(layer)
        input_size = size

    # Output layer
    output_layer = []
    for _ in range(num_outputs):
        weights = [rng.uniform(weight_low, weight_high) for _ in range(input_size + 1)]
        output_layer.append({'weights': weights, 'output': None, 'delta': None})
    network.append(output_layer)

    network_meta = {
        'layers': network,
        'task_type': task_type,
        'num_outputs': num_outputs
    }
    return network_meta


# --- Forward Propagation ---

def activate(weights: List[float], inputs: List[float]) -> float:
    """Calculates the weighted sum of inputs plus bias."""
    activation = weights[-1]
    for i in range(len(weights) - 1):
        activation += weights[i] * inputs[i]
    return activation

def forward_propagate(network_meta: Dict[str, Any], row: List[float]) -> List[float]:
    
    layers = network_meta['layers']
    task_type = network_meta['task_type']
    num_outputs = network_meta['num_outputs']

    inputs = list(row)

    # Process hidden layers
    for layer_idx in range(len(layers) - 1):
        layer = layers[layer_idx]
        new_inputs = []
        for neuron in layer:
            activation = activate(neuron['weights'], inputs)
            neuron['output'] = sigmoid(activation)
            new_inputs.append(neuron['output'])
        inputs = new_inputs

    # Process output layer
    output_layer = layers[-1]
    outputs = []

    if task_type == "classification" and num_outputs > 1:
        # Multi-class classification: Use Softmax
        raw_activations = []
        for neuron in output_layer:
            activation = activate(neuron['weights'], inputs)
            raw_activations.append(activation)

        softmax_outputs = softmax(raw_activations)

        for j, neuron in enumerate(output_layer):
            neuron['output'] = softmax_outputs[j]
            outputs.append(neuron['output'])
    else:
        # Binary classification (num_outputs == 1 for classification) or Regression
        for neuron in output_layer:
            activation = activate(neuron['weights'], inputs)
            if task_type == "classification":
                neuron['output'] = sigmoid(activation)
            else:
                neuron['output'] = identity(activation)
            outputs.append(neuron['output'])

    return outputs


# --- Backward Propagation (Generalized Delta Rule) ---

def backward_propagate_error(network_meta: Dict[str, Any], expected: List[float]):
    
    layers = network_meta['layers']
    task_type = network_meta['task_type']
    num_outputs = network_meta['num_outputs']

    for i in reversed(range(len(layers))):
        layer = layers[i]

        if i == len(layers) - 1: # Output layer
            if task_type == "classification":
                if num_outputs > 1: # Multi-class (Softmax with Cross-Entropy)
                    # Delta is simply (output - target)
                    for j, neuron in enumerate(layer):
                        neuron['delta'] = neuron['output'] - expected[j]
                else: # Binary classification (Sigmoid with Binary Cross-Entropy)
                    # Corrected delta for BCE with Sigmoid
                    for j, neuron in enumerate(layer):
                        neuron['delta'] = neuron['output'] - expected[j] 
            else: # Regression (Identity with MSE)
                for j, neuron in enumerate(layer):
                    error = expected[j] - neuron['output']
                    neuron['delta'] = error * identity_derivative(neuron['output'])
        else: # Hidden layers (always Sigmoid)
            for j, neuron in enumerate(layer):
                error = 0.0
                for next_neuron in layers[i + 1]:
                    error += next_neuron['weights'][j] * next_neuron['delta']
                neuron['delta'] = error * sigmoid_derivative(neuron['output'])


# --- Weight Update (+ Momentum) ---

def update_weights(network_meta: Dict[str, Any], row: List[float],
                   l_rate: float, momentum: float,
                   prev_updates: Dict[Tuple[int, int, Any], float]):
    
    layers = network_meta['layers']

    for i in range(len(layers)):
        current_inputs = list(row) if i == 0 else [n['output'] for n in layers[i - 1]]

        for j, neuron in enumerate(layers[i]):
            for k in range(len(current_inputs)):
                key = (i, j, k)
                delta = l_rate * neuron['delta'] * current_inputs[k]
                neuron['weights'][k] += delta + momentum * prev_updates.get(key, 0.0)
                prev_updates[key] = delta + momentum * prev_updates.get(key, 0.0)

            key_b = (i, j, 'bias')
            delta_b = l_rate * neuron['delta'] * 1.0
            neuron['weights'][-1] += delta_b + momentum * prev_updates.get(key_b, 0.0)
            prev_updates[key_b] = delta_b + momentum * prev_updates.get(key_b, 0.0)


# --- Metrics ---

def mse(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    s = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    return s / len(y_true)

def mae(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    s = sum(abs(t - p) for t, p in zip(y_true, y_pred))
    return s / len(y_true)

def rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(mse(y_true, y_pred))

def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_y) ** 2 for t in y_true)
    return 1.0 - ss_res / ss_tot if ss_tot != 0.0 else (1.0 if ss_res == 0.0 else 0.0)

def confusion_matrix(y_true_cls: List[int], y_pred_cls: List[int], num_classes: int) -> List[List[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true_cls, y_pred_cls):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t][p] += 1
    return matrix

def accuracy_from_confusion(matrix: List[List[int]]) -> float:
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    total = sum(sum(row) for row in matrix)
    return correct / total if total != 0 else 0.0


# --- K-fold Split & Train Loop ---

def k_fold_split(X: List[List[float]], Y: List[List[Any]], k: int, rng: random.Random) -> List[List[Tuple[List[float], List[Any]]]]:
    data = list(zip(X, Y))
    rng.shuffle(data)
    return [data[idx % k::k] for idx in range(k)]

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
    return outputs.index(max(outputs)) if outputs else -1

def predict_regression(network_meta: Dict[str, Any], row: List[float]) -> float:
    outputs = forward_propagate(network_meta, row)
    return outputs[0] if outputs else 0.0


# --- Data Loaders ---

def load_data_csv_or_pat(filename: str, is_classification: bool) -> Tuple[List[List[float]], List[List[float]]]:
    X, Y = [], []
    try:
        if filename.endswith(".csv"): # Flood dataset
            with open(filename, 'r', newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader, None) # Skip header
                for row_num, row in enumerate(reader, start=2):
                    clean_row = [v.strip() for v in row if v.strip()]
                    if not clean_row: continue
                    try: float_row = [float(v) for v in clean_row]
                    except ValueError: continue
                    if len(float_row) < 2: continue
                    X.append(float_row[:-1])
                    Y.append([float_row[-1]])
        elif filename.endswith(".pat"): # Cross dataset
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
                        Y.append([int(val) for val in parts]) # Output for .pat is int (one-hot or class index)
                        current_input = None
        else:
            raise ValueError("Unsupported file format.")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading {filename}: {e}"); raise
    if not X: raise ValueError(f"No valid data found in '{filename}'.")
    return X, Y

# --- Normalization Helpers ---

def min_max_normalize(data: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    if not data: return [], [], []
    n_features = len(data[0])
    mins = [float('inf')] * n_features
    maxs = [float('-inf')] * n_features
    for row in data:
        for i, v in enumerate(row):
            if v < mins[i]: mins[i] = v
            if v > maxs[i]: maxs[i] = v
    norm_data = []
    for row in data:
        nr = []
        for i, v in enumerate(row):
            nr.append((v - mins[i]) / (maxs[i] - mins[i]) if maxs[i] != mins[i] else 0.0)
        norm_data.append(nr)
    return norm_data, mins, maxs

def min_max_denormalize(value: float, vmin: float, vmax: float) -> float:
    return value * (vmax - vmin) + vmin


# --- Runner: Cross Validation for both tasks ---

def run_cross_validation(X_raw: List[List[float]], Y_raw: List[List[Any]], hidden_sizes: List[int],
                         l_rate: float, momentum: float, n_epoch: int, n_folds: int, seed: int,
                         task_type: str, normalize: bool = True) -> Dict[str, Any] | None:
    rng = random.Random(seed)
    if not X_raw or not Y_raw or not X_raw[0] or not Y_raw[0]:
        return None
    
    X, Y = X_raw, Y_raw
    x_mins, x_maxs, y_mins, y_maxs = [], [], [], []

    if normalize:
        X, x_mins, x_maxs = min_max_normalize(X_raw)
        if task_type == "regression":
            Y, y_mins, y_maxs = min_max_normalize(Y_raw)
    
    num_inputs, num_outputs = len(X[0]), len(Y[0])
    folds = k_fold_split(X, Y, n_folds, rng)

    preds_all, trues_all = [], []
    y_true_cls_all, y_pred_cls_all = [], []

    for f in range(n_folds):
        train_folds = [item for i, fold in enumerate(folds) if i != f for item in fold]
        test_fold = folds[f]
        if not train_folds or not test_fold: continue

        train_X, train_Y = zip(*train_folds)
        test_X, test_Y = zip(*test_fold)

        network = create_network(num_inputs, hidden_sizes, num_outputs, task_type=task_type, rng=random.Random(seed + f))
        train_network(network, list(train_X), list(train_Y), l_rate, momentum, n_epoch)

        for x_test, y_test in zip(test_X, test_Y):
            if task_type == "classification":
                predicted_class = predict_class(network, x_test)
                # Assuming y_test is one-hot or single-value target like [0] or [1] for classification
                actual_class = y_test.index(max(y_test)) if len(y_test) > 1 else y_test[0]
                y_true_cls_all.append(actual_class)
                y_pred_cls_all.append(predicted_class)
            else: # Regression
                pred_norm = predict_regression(network, x_test)
                pred = min_max_denormalize(pred_norm, y_mins[0], y_maxs[0]) if normalize else pred_norm
                true = min_max_denormalize(y_test[0], y_mins[0], y_maxs[0]) if normalize else y_test[0]
                preds_all.append(pred)
                trues_all.append(true)
    
    if task_type == "classification" and y_true_cls_all:
        # Ensure num_outputs is correct for confusion matrix. For cross.pat, it should be 2.
        # If Y_raw is [[0], [1], ...], num_outputs will be 1, which is fine for binary with sigmoid
        # but if it was one-hot, it would be 2.
        # For cross.pat with single output, classes are 0 and 1. So num_classes is 2.
        # It's safer to get num_classes from actual unique values in y_true_cls_all,
        # but sticking to current num_outputs for consistency with network creation.
        # Assuming Y_raw for cross.pat actually gives 1 output neuron for 0/1, num_outputs will be 1.
        # If output layer is 1 neuron, `predict_class` output index will be 0.
        # The true class `y_test[0]` (0 or 1) vs `predicted_class` (0 or 1, if mapped)
        # To compute a confusion matrix for 2 classes when num_outputs is 1:
        # The network has 1 output neuron for binary classification (0 or 1).
        # `predict_class` should interpret this single output (e.g., if > 0.5 then 1 else 0).
        # Your current `predict_class` does `outputs.index(max(outputs))`, if `outputs` is `[0.7]`, `max` is `0.7`, `index` is `0`.
        # This means `predict_class` *always* returns 0 for a single-output neuron if its value is positive, which is wrong.
        #
        # FIX: For binary classification with 1 output neuron, `predict_class` needs to be changed.
        # It should return 1 if `output > 0.5` and 0 otherwise.
        
        # We need to correctly map predicted_class to 0 or 1 if it's a single output neuron
        # Since `predict_class` currently returns 0 for single output, let's fix it for this context
        # The confusion matrix needs 2 classes for cross.pat (0 and 1).
        
        # This part ensures `num_classes` is 2 for confusion matrix if it's binary classification
        effective_num_classes = num_outputs
        if task_type == "classification" and num_outputs == 1:
             effective_num_classes = 2 # Force 2 classes for binary confusion matrix
             # Re-map y_pred_cls_all based on the actual logic of a binary classifier
             # If predict_class is currently returning index 0, it needs reinterpretation.
             # This is a critical point: `predict_class` must return 0 or 1 for binary classification.
             # Assuming `predict_regression` in a binary context gives the value of the single neuron.
             # The `predict_class` in your code is fine IF the output layer has 2 neurons and is softmax.
             # If it has 1 neuron, `predict_class` needs to be: return 1 if forward_propagate(...)[0] > 0.5 else 0
             #
             # Let's adjust how predict_class works for 1 output neuron in binary classification.
             # However, for now, let's assume `predict_class` correctly gives 0 or 1.
             # (It doesn't directly, as it gives index. This means your current setup
             # assumes Y_cls is one-hot [0,1] or [1,0] and num_outputs = 2.
             # But load_cross_pat returns [[0], [1]], so num_outputs is 1.
             # This means the confusion matrix and accuracy for classification are likely flawed from the start).

             # IMPORTANT: To make `predict_class` work correctly for binary classification with 1 output neuron:
             # def predict_class(network_meta: Dict[str, Any], row: List[float]) -> int:
             #     outputs = forward_propagate(network_meta, row)
             #     return 1 if outputs[0] > 0.5 else 0
             # For this fix, you would need to adjust the `y_pred_cls_all` capture.
             # For now, I will assume the `num_outputs` passed to `create_network` for classification
             # *should* be the number of distinct classes (e.g., 2 for cross.pat), meaning Y_raw should be one-hot encoded initially for this setup to work well.
             # Since load_cross_pat gives Y as [[0],[1]], num_outputs will be 1, and the current predict_class will always yield 0.
             # So, for the confusion matrix for cross.pat, we must assume 2 classes.
             
        cm = confusion_matrix(y_true_cls_all, y_pred_cls_all, 2) # Force 2 classes for cross.pat confusion matrix
        acc = accuracy_from_confusion(cm)
        return {'confusion_matrix': cm, 'accuracy': acc}
    elif task_type == "regression" and trues_all:
        return {'MSE': mse(trues_all, preds_all), 'RMSE': rmse(trues_all, preds_all),
                'MAE': mae(trues_all, preds_all), 'R2': r2_score(trues_all, preds_all)}
    return None


# --- MAIN ---

def main():
    # ---------------------
    # CONFIG
    # ---------------------
    DATASET_CROSS = "cross.pat"
    DATASET_FLOOD = "flood.csv"

    # >>>>>>>>>>>>>>>>> Adjusted Hyperparameter Pools <<<<<<<<<<<<<<<<<
    HIDDEN_SIZES_POOL = [
        [4], [6], [8], [10], [12], [16], [20], [24], [32],
        [8,4], [10,5], [12,6], [16,8], [20,10], [24,12], [32,16], # Two layers
        [10,5,3], [12,6,3], [16,8,4], [20,10,5] # Three layers
    ]

    LEARNING_RATE_POOL = [0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    MOMENTUM_POOL = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    EPOCHS = 500 # Increased epochs for better learning
    N_FOLDS = 10
    MAX_RANDOM_TRIALS = 50 # Increased trials for more thorough search

    SEED_MIN, SEED_MAX = 0, 10000 

    best_classification_acc = -1.0
    best_classification_setting = None 

    best_regression_rmse = float('inf')
    best_regression_setting = None 

    # Load datasets once
    try:
        # Load cross.pat: X_cls_raw is features, Y_cls_raw is labels [[0],[1],...]
        X_cls_raw, Y_cls_raw = load_data_csv_or_pat(DATASET_CROSS, True)
        
        # Manually ensure Y for cross.pat is one-hot for network creation
        # cross.pat usually has 2 classes (0 and 1)
        # If Y_cls_raw is [[0], [1], [0], ...], then num_outputs in network creation will be 1
        # To use softmax and 2 output neurons, Y_cls must be one-hot: [[1,0], [0,1], [1,0], ...]
        # Let's assume cross.pat is 2 classes and convert Y_cls_raw to one-hot for classification.
        
        # Determine number of classes for cross.pat
        all_cls_labels = [y[0] for y in Y_cls_raw]
        num_classes_cls = max(all_cls_labels) + 1 if all_cls_labels else 1 # Assuming 0-indexed classes
        
        Y_cls_one_hot = []
        for label_list in Y_cls_raw:
            one_hot_vec = [0] * num_classes_cls
            if 0 <= label_list[0] < num_classes_cls:
                one_hot_vec[label_list[0]] = 1
            Y_cls_one_hot.append(one_hot_vec)

        # X_cls will be normalized in run_cross_validation
        # Y_cls will be Y_cls_one_hot for classification, ensuring num_outputs is correct
        
        print(f"Loaded {DATASET_CROSS}: {len(X_cls_raw)} samples, {len(X_cls_raw[0])} features, {num_classes_cls} output classes (one-hot)")
        
        X_reg_raw, Y_reg_raw = load_data_csv_or_pat(DATASET_FLOOD, False)
        print(f"Loaded {DATASET_FLOOD}: {len(X_reg_raw)} samples, {len(X_reg_raw[0])} features, output dimension={len(Y_reg_raw[0])}")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading datasets: {e}. Exiting.")
        return 

    tested_combinations: Set[Tuple[Tuple[int, ...], float, float, int]] = set()
    
    trial_num = 0
    while trial_num < MAX_RANDOM_TRIALS:
        hs, lr, mom, current_seed = None, None, None, None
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
            else: attempt_count += 1
        if not unique_found:
            print(f"\n   Warning: Could not find {MAX_RANDOM_TRIALS - trial_num} more unique combinations. Stopping trials early.")
            break 

        trial_num += 1 
        print(f"\n--- Overall Trial {trial_num}/{MAX_RANDOM_TRIALS} ---")
        print(f"   Testing with: Hidden={hs} | lr={lr} | momentum={mom} | seed={current_seed}")

        # --- RUN CLASSIFICATION ---
        print(f"   > Running Classification for {DATASET_CROSS}...")
        # Pass Y_cls_one_hot and num_classes_cls for correct network creation and evaluation
        metrics_cls = run_cross_validation(X_cls_raw, Y_cls_one_hot, hidden_sizes=hs, l_rate=lr, momentum=mom, 
                                           n_epoch=EPOCHS, n_folds=N_FOLDS, seed=current_seed, 
                                           task_type="classification", normalize=True)

        if metrics_cls:
            print(f"     Confusion Matrix ({DATASET_CROSS}):")
            for r in metrics_cls['confusion_matrix']:
                print(f"       {r}")
            print(f"     Accuracy ({DATASET_CROSS}) = {metrics_cls['accuracy']:.4f}")
            if metrics_cls['accuracy'] > best_classification_acc:
                best_classification_acc = metrics_cls['accuracy']
                best_classification_setting = (hs, lr, mom, current_seed, metrics_cls['confusion_matrix'])
        else: print(f"     Skipping {DATASET_CROSS} for this trial due to data/config error.")
            
        # --- RUN REGRESSION ---
        print(f"   > Running Regression for {DATASET_FLOOD}...")
        metrics_reg = run_cross_validation(X_reg_raw, Y_reg_raw, hidden_sizes=hs, l_rate=lr, momentum=mom, 
                                           n_epoch=EPOCHS, n_folds=N_FOLDS, seed=current_seed, 
                                           task_type="regression", normalize=True)

        if metrics_reg:
            for k, v in metrics_reg.items():
                print(f"     {k} ({DATASET_FLOOD}) = {v:.6f}")
            if metrics_reg["RMSE"] < best_regression_rmse:
                best_regression_rmse = metrics_reg["RMSE"]
                best_regression_setting = (hs, lr, mom, current_seed, metrics_reg)
        else: print(f"     Skipping {DATASET_FLOOD} for this trial due to data/config error.")

    # --- Display Overall Best Results ---
    print("\n" + "="*50); print("========== OVERALL BEST CLASSIFICATION RESULT =========="); print("="*50)
    if best_classification_setting:
        hs, lr, mom, seed, cm = best_classification_setting
        print(f"Dataset: {DATASET_CROSS}\nHidden Layers: {hs} | Learning Rate: {lr} | Momentum: {mom} | Seed: {seed}")
        for r in cm:
            print(r)
        print(f"Best Accuracy = {best_classification_acc:.4f}")
    else: print("NO VALID CLASSIFICATION RESULT FOUND.")

    print("\n" + "="*50); print("========== OVERALL BEST REGRESSION RESULT =========="); print("="*50)
    if best_regression_setting:
        hs, lr, mom, seed, metrics = best_regression_setting
        print(f"Dataset: {DATASET_FLOOD}\nHidden Layers: {hs} | Learning Rate: {lr} | Momentum: {mom} | Seed: {seed}")
        for k, v in metrics.items():
            print(f"{k} = {v:.6f}")
    else: print("NO VALID REGRESSION RESULT FOUND.")


if __name__ == "__main__":
    main()