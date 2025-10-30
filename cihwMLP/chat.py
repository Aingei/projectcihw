import math
import random
import csv
import os
from typing import List, Tuple, Dict, Any, Set

# --- Utility: Activation & Derivatives ---
def sigmoid(x: float) -> float: return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
def sigmoid_derivative(output: float) -> float: return output * (1.0 - output)
def identity(x: float) -> float: return x
def identity_derivative(output: float) -> float: return 1.0
def softmax(outputs: List[float]) -> List[float]:
    if not outputs: return []
    exps = [math.exp(o - max(outputs)) for o in outputs]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps] if sum_exps != 0 else [0.0] * len(outputs)

# --- Network Builder ---
def create_network(num_inputs: int, hidden_sizes: List[int], num_outputs: int,
                   task_type: str = "classification", weight_low: float = -0.5,
                   weight_high: float = 0.5, rng: random.Random = None) -> Dict[str, Any]:
    rng = rng or random.Random()
    network = []
    input_size = num_inputs
    for size in hidden_sizes:
        layer = [{'weights': [rng.uniform(weight_low, weight_high) for _ in range(input_size + 1)], 'output': None, 'delta': None} for _ in range(size)]
        network.append(layer)
        input_size = size
    output_layer = [{'weights': [rng.uniform(weight_low, weight_high) for _ in range(input_size + 1)], 'output': None, 'delta': None} for _ in range(num_outputs)]
    network.append(output_layer)
    return {'layers': network, 'task_type': task_type, 'num_outputs': num_outputs}

# --- Forward Propagation ---
def activate(weights: List[float], inputs: List[float]) -> float:
    activation = weights[-1]
    for i in range(len(weights) - 1): activation += weights[i] * inputs[i]
    return activation

def forward_propagate(network_meta: Dict[str, Any], row: List[float]) -> List[float]:
    layers, task_type, num_outputs = network_meta['layers'], network_meta['task_type'], network_meta['num_outputs']
    inputs = list(row)
    for layer_idx in range(len(layers) - 1):
        layer, new_inputs = layers[layer_idx], []
        for neuron in layer:
            neuron['output'] = sigmoid(activate(neuron['weights'], inputs))
            new_inputs.append(neuron['output'])
        inputs = new_inputs
    output_layer = layers[-1]
    if task_type == "classification" and num_outputs > 1:
        raw_activations = [activate(neuron['weights'], inputs) for neuron in output_layer]
        softmax_outputs = softmax(raw_activations)
        for j, neuron in enumerate(output_layer): neuron['output'] = softmax_outputs[j]
        return softmax_outputs
    else:
        outputs = []
        for neuron in output_layer:
            neuron['output'] = sigmoid(activate(neuron['weights'], inputs)) if task_type == "classification" else identity(activate(neuron['weights'], inputs))
            outputs.append(neuron['output'])
        return outputs

# --- Backward Propagation (Generalized Delta Rule) ---
def backward_propagate_error(network_meta: Dict[str, Any], expected: List[float]):
    layers, task_type, num_outputs = network_meta['layers'], network_meta['task_type'], network_meta['num_outputs']
    for i in reversed(range(len(layers))):
        layer = layers[i]
        if i == len(layers) - 1: # Output layer
            for j, neuron in enumerate(layer):
                if task_type == "classification":
                    neuron['delta'] = neuron['output'] - expected[j] # BCE delta
                else:
                    neuron['delta'] = (expected[j] - neuron['output']) * identity_derivative(neuron['output']) # MSE delta
        else: # Hidden layers
            for j, neuron in enumerate(layer):
                error = sum(next_neuron['weights'][j] * next_neuron['delta'] for next_neuron in layers[i + 1])
                neuron['delta'] = error * sigmoid_derivative(neuron['output'])

# --- Weight Update (+ Momentum) ---
def update_weights(network_meta: Dict[str, Any], row: List[float], l_rate: float, momentum: float, prev_updates: Dict[Tuple[int, int, Any], float]):
    layers = network_meta['layers']
    for i, layer in enumerate(layers):
        current_inputs = list(row) if i == 0 else [n['output'] for n in layers[i - 1]]
        for j, neuron in enumerate(layer):
            for k in range(len(current_inputs)):
                key = (i, j, k)
                update = l_rate * neuron['delta'] * current_inputs[k] + momentum * prev_updates.get(key, 0.0)
                neuron['weights'][k] += update
                prev_updates[key] = update
            key_b = (i, j, 'bias')
            update_b = l_rate * neuron['delta'] * 1.0 + momentum * prev_updates.get(key_b, 0.0)
            neuron['weights'][-1] += update_b
            prev_updates[key_b] = update_b

# --- Metrics ---
def mse(y_true: List[float], y_pred: List[float]) -> float: return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
def mae(y_true: List[float], y_pred: List[float]) -> float: return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
def rmse(y_true: List[float], y_pred: List[float]) -> float: return math.sqrt(mse(y_true, y_pred))
def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true: return 0.0
    mean_y, ss_res = sum(y_true) / len(y_true), sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_y) ** 2 for t in y_true)
    return 1.0 - ss_res / ss_tot if ss_tot != 0.0 else (1.0 if ss_res == 0.0 else 0.0)
def confusion_matrix(y_true_cls: List[int], y_pred_cls: List[int], num_classes: int) -> List[List[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true_cls, y_pred_cls):
        if 0 <= t < num_classes and 0 <= p < num_classes: matrix[t][p] += 1
    return matrix
def accuracy_from_confusion(matrix: List[List[int]]) -> float:
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    total = sum(sum(row) for row in matrix)
    return correct / total if total != 0 else 0.0

# --- K-fold Split & Train Loop ---
def k_fold_split(X: List[List[float]], Y: List[List[Any]], k: int, rng: random.Random) -> List[List[Tuple[List[float], List[Any]]]]:
    data, folds = list(zip(X, Y)), [[] for _ in range(k)]
    rng.shuffle(data)
    for i, item in enumerate(data): folds[i % k].append(item)
    return folds

def train_network(network_meta: Dict[str, Any], train_X: List[List[float]], train_Y: List[List[float]], l_rate: float, momentum: float, n_epoch: int):
    prev_updates, combined_train_data = {}, list(zip(train_X, train_Y))
    for _ in range(n_epoch):
        random.shuffle(combined_train_data)
        for x, y_true in combined_train_data:
            forward_propagate(network_meta, x)
            backward_propagate_error(network_meta, y_true)
            update_weights(network_meta, x, l_rate, momentum, prev_updates)

# --- Predict functions ---
def predict_class(network_meta: Dict[str, Any], row: List[float]) -> int:
    outputs = forward_propagate(network_meta, row)
    if not outputs: return -1
    if network_meta['num_outputs'] == 1: return 1 if outputs[0] > 0.5 else 0
    else: return outputs.index(max(outputs))
def predict_regression(network_meta: Dict[str, Any], row: List[float]) -> float:
    outputs = forward_propagate(network_meta, row)
    return outputs[0] if outputs else 0.0

# --- Data Loaders ---
def load_data_csv_or_pat(filename: str, is_classification: bool) -> Tuple[List[List[float]], List[List[float]]]:
    X, Y = [], []
    with open(filename, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f) if filename.endswith(".csv") else f
        if filename.endswith(".csv"): next(reader, None) # Skip header
        current_input = None
        for row_num, row_data in enumerate(reader):
            if filename.endswith(".csv"):
                clean_row = [v.strip() for v in row_data if v.strip()]
                if not clean_row: continue
                float_row = [float(v) for v in clean_row]
                if len(float_row) < 2: continue
                X.append(float_row[:-1])
                Y.append([float_row[-1]])
            else: # .pat file
                line = row_data.strip()
                if not line or line.startswith('p'): continue
                parts = line.split()
                if current_input is None:
                    current_input = [float(val) for val in parts]
                else:
                    X.append(current_input)
                    Y.append([int(val) for val in parts])
                    current_input = None
    if not X: raise ValueError(f"No valid data found in '{filename}'.")
    return X, Y

# --- Normalization Helpers ---
def min_max_normalize(data: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    if not data or not data[0]: return [], [], []
    n_features, mins, maxs = len(data[0]), [float('inf')] * n_features, [float('-inf')] * n_features
    for row in data:
        for i, v in enumerate(row):
            if v < mins[i]: mins[i] = v
            if v > maxs[i]: maxs[i] = v
    norm_data = [[((v - mins[i]) / (maxs[i] - mins[i]) if maxs[i] != mins[i] else 0.0) for i, v in enumerate(row)] for row in data]
    return norm_data, mins, maxs
def min_max_denormalize(value: float, vmin: float, vmax: float) -> float: return value * (vmax - vmin) + vmin

# --- Runner: Cross Validation ---
def run_cross_validation(X_raw: List[List[float]], Y_raw: List[List[Any]], hidden_sizes: List[int],
                         l_rate: float, momentum: float, n_epoch: int, n_folds: int, seed: int,
                         task_type: str, normalize: bool = True) -> Dict[str, Any] | None:
    rng = random.Random(seed)
    if not X_raw or not Y_raw or not X_raw[0] or not Y_raw[0]: return None
    X, Y = X_raw, Y_raw
    x_mins, x_maxs, y_mins, y_maxs = [], [], [], []
    if normalize:
        X, x_mins, x_maxs = min_max_normalize(X_raw)
        if task_type == "regression": Y, y_mins, y_maxs = min_max_normalize(Y_raw)
    num_inputs, num_outputs = len(X[0]), len(Y[0])
    folds = k_fold_split(X, Y, n_folds, rng)
    preds_all, trues_all, y_true_cls_all, y_pred_cls_all = [], [], [], []
    for f_idx in range(n_folds):
        train_folds = [item for i, fold in enumerate(folds) if i != f_idx for item in fold]
        test_fold = folds[f_idx]
        if not train_folds or not test_fold: continue
        train_X, train_Y = zip(*train_folds)
        test_X, test_Y = zip(*test_fold)
        network = create_network(num_inputs, hidden_sizes, num_outputs, task_type=task_type, rng=random.Random(seed + f_idx))
        train_network(network, list(train_X), list(train_Y), l_rate, momentum, n_epoch)
        for x_test, y_test in zip(test_X, test_Y):
            if task_type == "classification":
                predicted_class = predict_class(network, x_test)
                actual_class = y_test.index(max(y_test)) if num_outputs > 1 else y_test[0]
                y_true_cls_all.append(actual_class)
                y_pred_cls_all.append(predicted_class)
            else:
                pred_norm = predict_regression(network, x_test)
                pred = min_max_denormalize(pred_norm, y_mins[0], y_maxs[0]) if normalize and y_mins else pred_norm
                true = min_max_denormalize(y_test[0], y_mins[0], y_maxs[0]) if normalize and y_mins else y_test[0]
                preds_all.append(pred)
                trues_all.append(true)
    if task_type == "classification" and y_true_cls_all:
        actual_num_classes = max(max(y_true_cls_all, default=0), max(y_pred_cls_all, default=0)) + 1
        cm = confusion_matrix(y_true_cls_all, y_pred_cls_all, actual_num_classes)
        return {'confusion_matrix': cm, 'accuracy': accuracy_from_confusion(cm)}
    elif task_type == "regression" and trues_all:
        return {'MSE': mse(trues_all, preds_all), 'RMSE': rmse(trues_all, preds_all),
                'MAE': mae(trues_all, preds_all), 'R2': r2_score(trues_all, preds_all)}
    return None

# --- MAIN ---
def main():
    DATASET_CROSS, DATASET_FLOOD = "cross.pat", "flood.csv"
    HIDDEN_SIZES_POOL = [[4], [8], [12], [16], [8,4], [16,8], [12,6,3], [20,10,5]]
    LEARNING_RATE_POOL = [0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
    MOMENTUM_POOL = [0.0, 0.5, 0.8, 0.9, 0.95]
    EPOCHS, N_FOLDS, MAX_RANDOM_TRIALS, SEED_MIN, SEED_MAX = 300, 10, 20, 0, 10000

    best_cls_acc, best_cls_setting = -1.0, None 
    best_reg_rmse, best_reg_setting = float('inf'), None 

    try:
        X_cls_raw, Y_cls_raw = load_data_csv_or_pat(DATASET_CROSS, True)
        num_classes_cls = max([y[0] for y in Y_cls_raw]) + 1 if Y_cls_raw else 1
        Y_cls_final = [[1.0 if label_list[0] == i else 0.0 for i in range(num_classes_cls)] for label_list in Y_cls_raw]
        print(f"Loaded {DATASET_CROSS}: {len(X_cls_raw)} samples, {len(X_cls_raw[0])} features, {num_classes_cls} output classes (one-hot prepared)")
        
        X_reg_raw, Y_reg_raw = load_data_csv_or_pat(DATASET_FLOOD, False)
        print(f"Loaded {DATASET_FLOOD}: {len(X_reg_raw)} samples, {len(X_reg_raw[0])} features, output dimension={len(Y_reg_raw[0])}")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading datasets: {e}. Exiting.")
        return 

    tested_combinations = set()
    trial_num = 0
    while trial_num < MAX_RANDOM_TRIALS:
        hs = random.choice(HIDDEN_SIZES_POOL)
        lr = random.choice(LEARNING_RATE_POOL)
        mom = random.choice(MOMENTUM_POOL)
        current_seed = random.randint(SEED_MIN, SEED_MAX) 
        combination = (tuple(hs), lr, mom, current_seed) 
        if combination in tested_combinations: continue
        tested_combinations.add(combination)
        
        trial_num += 1 
        print(f"\n--- Overall Trial {trial_num}/{MAX_RANDOM_TRIALS} ---")
        print(f"   Testing with: Hidden={hs} | lr={lr} | momentum={mom} | seed={current_seed}")

        # CLASSIFICATION
        print(f"   > Running Classification for {DATASET_CROSS}...")
        metrics_cls = run_cross_validation(X_cls_raw, Y_cls_final, hidden_sizes=hs, l_rate=lr, momentum=mom, 
                                           n_epoch=EPOCHS, n_folds=N_FOLDS, seed=current_seed, task_type="classification")
        if metrics_cls:
            print(f"     Accuracy ({DATASET_CROSS}) = {metrics_cls['accuracy']:.4f}")
            if metrics_cls['accuracy'] > best_cls_acc:
                best_cls_acc = metrics_cls['accuracy']
                best_cls_setting = (hs, lr, mom, current_seed, metrics_cls['confusion_matrix'])
        else: print(f"     Skipping {DATASET_CROSS} for this trial.")
            
        # REGRESSION
        print(f"   > Running Regression for {DATASET_FLOOD}...")
        metrics_reg = run_cross_validation(X_reg_raw, Y_reg_raw, hidden_sizes=hs, l_rate=lr, momentum=mom, 
                                           n_epoch=EPOCHS, n_folds=N_FOLDS, seed=current_seed, task_type="regression")
        if metrics_reg:
            print(f"     RMSE ({DATASET_FLOOD}) = {metrics_reg['RMSE']:.6f}")
            if metrics_reg["RMSE"] < best_reg_rmse:
                best_reg_rmse = metrics_reg["RMSE"]
                best_reg_setting = (hs, lr, mom, current_seed, metrics_reg)
        else: print(f"     Skipping {DATASET_FLOOD} for this trial.")

    # --- Display Overall Best Results ---
    print("\n" + "="*50); print("========== OVERALL BEST CLASSIFICATION RESULT =========="); print("="*50)
    if best_cls_setting:
        hs, lr, mom, seed, cm = best_cls_setting
        print(f"Dataset: {DATASET_CROSS}\nHidden Layers: {hs} | Learning Rate: {lr} | Momentum: {mom} | Seed: {seed}")
        print("Confusion Matrix:")
        for r_idx, r_val in enumerate(cm): print(f"  Class {r_idx} True: {r_val}")
        print(f"Best Accuracy = {best_cls_acc:.4f}")
    else: print("NO VALID CLASSIFICATION RESULT FOUND.")

    print("\n" + "="*50); print("========== OVERALL BEST REGRESSION RESULT =========="); print("="*50)
    if best_reg_setting:
        hs, lr, mom, seed, metrics = best_reg_setting
        print(f"Dataset: {DATASET_FLOOD}\nHidden Layers: {hs} | Learning Rate: {lr} | Momentum: {mom} | Seed: {seed}")
        for k, v in metrics.items(): print(f"{k} = {v:.6f}")
    else: print("NO VALID REGRESSION RESULT FOUND.")

if __name__ == "__main__":
    main()