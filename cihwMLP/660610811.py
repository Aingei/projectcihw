
import numpy as np 
import random #ใช้สุ่ม
import math
import matplotlib.pyplot as plt #ใช้วาดกราฟ

# Data informationing Functions ฟังก์ชันนี้เลือกว่าจะอ่าน ข้อมูลทำนายตัวเลข (regression) หรือ ข้อมูลจำแนกกลุ่ม (classification)
def information_data(data_type="regression"):
    if data_type == "regression":
        return information_regression()
    elif data_type == "classification":
        return information_classification()
    else:
        raise ValueError("Unknown data_type. Use 'regression' or 'classification'.")

# อ่านข้อมูลจากไฟล์ flood.txt เพื่อทำ regression (ทำนายค่าตัวเลข)
def information_regression(filename='flood.txt'):
    dataset = []
    with open(filename, "r", encoding="utf-8") as file:
        lines = file.readlines()

    # Read data, skipping the first 2 lines (header/comments)
    for line in lines[2:]:
        parts = line.strip().split()
        if not parts: # Skip empty lines
            continue
        try:
            row = [float(x) for x in parts]  # แปลงข้อความเป็นตัวเลข
            dataset.append(row)
        except ValueError: # Skip lines with non-numeric data
            continue

    dataset = np.array(dataset)
    np.random.shuffle(dataset) # สลับลำดับข้อมูลแบบสุ่ม

    # สูตร Min-Max Normalization x' = (x - min) / (max - min)
    # x_normalized = (x - min) / (max - min)
    min_vals = np.min(dataset, axis=0)
    max_vals = np.max(dataset, axis=0)
    eps = 1e-8 # กันหารด้วยศูนย์
    dataset = (dataset - min_vals) / (max_vals - min_vals + eps)

    # inputs = ค่าที่ใช้เป็นอินพุต (ทุกคอลัมน์ ยกเว้นคอลัมน์สุดท้าย)
    inputs = [row[:-1] for row in dataset]
    # targets = ค่าที่จะทำนาย (คอลัมน์สุดท้าย)
    targets = [[row[-1]] for row in dataset]

    return inputs, targets, min_vals, max_vals # คืนค่า (inputs, targets,maxvals,minvals)

# อ่านข้อมูลจาก cross.txt เพื่อทำ classification (การจัดกลุ่ม)
def information_classification(filename="cross.txt"):
    dataset = []
    with open(filename, "r", encoding="utf-8") as file:
        lines = file.readlines()

    # Read in chunks of 3 lines: skip first line, then input, then output
    for i in range(1, len(lines), 3):
        try:
            features = [float(x) for x in lines[i].strip().split()]
            labels = [float(x) for x in lines[i + 1].strip().split()]
            dataset.append(features + labels) # Combine features and labels into one row
        except (ValueError, IndexError): # Handle potential parsing errors or incomplete lines
            continue

    dataset = np.array(dataset)
    np.random.shuffle(dataset) # Shuffle the dataset randomly

    # Normalization เฉพาะ input (ไม่รวม output ที่เป็น one-hot)
    min_vals = np.min(dataset[:, :-2], axis=0) # Exclude the last two columns (labels)
    max_vals = np.max(dataset[:, :-2], axis=0)
    eps = 1e-8
    dataset[:, :-2] = (dataset[:, :-2] - min_vals) / (max_vals - min_vals + eps)

    # Separate inputs (all but last 2 columns) and targets (last 2 columns)
    inputs = [row[:-2] for row in dataset]
    targets = [row[-2:] for row in dataset] # Assuming targets are already one-hot encoded

    return inputs, targets

# --- Neural Network Class ---
class Network:
   
    def __init__(self, layers, lr=0.1, momentum=0.9, activate='sigmoid'): 
      
        self.layers = layers   # layers: กำหนดโครงสร้าง เช่น [8,16,1] = 8 อินพุต, 16 ซ่อน, 1 เอาต์พุต
        self.lr = lr # lr: ความเร็วในการเรียนรู้ (learning rate) (η)
        self.momentum = momentum  # momentum: ค่าช่วยจำการแก้ไขน้ำหนักเดิม (α)
        self.act_fn = activate # activate: ฟังก์ชันกระตุ้น เช่น sigmoid
        self.outputs = [] # Stores outputs of each layer during forward pass
        self._init_weights() # สร้างค่าน้ำหนักและ bias แบบสุ่ม

    # สร้างค่าน้ำหนักความสัมพันธ์ระหว่างเซลล์ประสาทแบบสุ่ม
    def _init_weights(self):
        np.random.seed(42)  # For reproducibility of initial weights
        self.weights = [] # น้ำหนัก w_ij
        self.biases = [] # bias b
        self.delta_w = [] # For momentum: stores previous weight changes
        self.delta_bias = [] # For momentum: stores previous bias changes

        for i in range(len(self.layers) - 1):
            # สร้างน้ำหนักแบบสุ่ม ระหว่าง -1 ถึง 1
            weight = np.random.uniform(-1, 1, (self.layers[i+1], self.layers[i]))
            bias = np.random.uniform(-1, 1, (self.layers[i+1],))
            self.weights.append(weight)
            self.biases.append(bias)
            self.delta_w.append(np.zeros_like(weight)) # Initialize delta_w with zeros
            self.delta_bias.append(np.zeros_like(bias)) # Initialize delta_bias with zeros

    def _activate(self, x): # ฟังก์ชันกระตุ้น (activation function)
        if self.act_fn == 'sigmoid':
            return 1 / (1 + np.exp(-x))
        elif self.act_fn == 'relu':
            return np.maximum(0, x)
        elif self.act_fn == 'tanh':
            return np.tanh(x)
        elif self.act_fn == 'linear':
            return x
        else:
            raise ValueError(f"Unsupported activation function: {self.act_fn}")

    def _activate_deriv(self, x_activated): # อนุพันธ์ของฟังก์ชันกระตุ้น (ใช้ตอน backpropagation)
        if self.act_fn == 'sigmoid':
            return x_activated * (1 - x_activated)
        elif self.act_fn == 'relu':
            # Derivative is 1 for x > 0, 0 for x <= 0. Handle 0 to avoid NaNs.
            return np.where(x_activated > 0, 1.0, 0.0)
        elif self.act_fn == 'tanh':
            return 1 - x_activated**2
        elif self.act_fn == 'linear':
            return np.ones_like(x_activated)
        else:
            raise ValueError(f"Unsupported activation function: {self.act_fn}")

    def forward(self, x):
       # ส่งข้อมูลผ่านแต่ละชั้น (Forward Propagation)
        self.outputs = [np.array(x, dtype=float)] # Store input as the first layer's output
        
        for i in range(len(self.weights)):
            # z = W * a_prev + b
            z = np.dot(self.weights[i], self.outputs[-1]) + self.biases[i] # บวก bias
            a = self._activate(z) # Apply activation
            self.outputs.append(a) # Store activated output for backpropagation
        
        return self.outputs[-1] # Return the final output of the network

    def backward(self, y_true):
       # Error = y - ŷ
        y_true = np.array(y_true, dtype=float) # Ensure y_true is a numpy array
        
        # Calculate error at the output layer
        error = y_true - self.outputs[-1]
        
        # delta_L = error * f'(output_L) # δ = (y - ŷ) * f'(ŷ)
        delta = error * self._activate_deriv(self.outputs[-1])

        # ปรับค่าน้ำหนัก  Δw = η·δ·a_prev + α·Δw_prev
        for i in reversed(range(len(self.weights))): 
            self.delta_w[i] = self.momentum * self.delta_w[i] + self.lr * np.outer(delta, self.outputs[i])
            
            # Update biases: delta_bias = momentum * old_delta_bias + lr * delta_current_layer
            self.delta_bias[i] = self.momentum * self.delta_bias[i] + self.lr * delta
            
            # Apply weight and bias updates
            self.weights[i] += self.delta_w[i]
            self.biases[i] += self.delta_bias[i]

            if i != 0: # δ_hidden = (W^T·δ) * f'(a_hidden)
                delta = np.dot(self.weights[i].T, delta) * self._activate_deriv(self.outputs[i])
        
        # ค่า Loss ที่ใช้: MSE = 1/n Σ (y - ŷ)^2
        return np.mean(error**2) 
    
    def train(self, input_data, target_output, max_epochs=10000, error_threshold=0.001, verbose=True):
        # ฝึกด้วย Gradient Descent     
        epoch = 0
        error_history = []
        
        # Loop until max_epochs is reached or error_threshold is met
        while epoch < max_epochs:
            total_error = 0
            # Combine inputs and targets and shuffle them for each epoch
            # This helps prevent the network from getting stuck in local minima
            combined_data = list(zip(input_data, target_output))
            random.shuffle(combined_data)
            
            # Process each sample in the shuffled dataset
            for x, y in combined_data:
                self.forward(x) # Perform forward pass
                total_error += self.backward(y) # Perform backward pass and accumulate error

            # Calculate average error for the current epoch
            avg_error = total_error / len(input_data)
            error_history.append(avg_error)
            
            # Print progress periodically or when threshold is met
            if verbose and ((epoch + 1) % 100 == 0 or avg_error <= error_threshold):
                print(f"Epoch = {epoch + 1} | Avg Error = {avg_error:.6f}")
            
            # Check for convergence
            if avg_error <= error_threshold:
                if verbose:
                    print(f"Training converged at Epoch {epoch + 1} with Avg Error = {avg_error:.6f}")
                break # Stop training
            
            epoch += 1 # Increment epoch counter
        return error_history

    def predict(self, X):
       
        predictions = []
        for x in X:
            predictions.append(self.forward(x)) # Get output for each sample
        return predictions

    def evaluate(self, X, Y, task='classification'):
       
        y_pred_raw = self.predict(X)

        if task == 'classification': # Accuracy = (จำนวนทายถูก) / (จำนวนทั้งหมด)
            # Convert raw outputs (e.g., [0.1, 0.9]) to class index (e.g., 1)
            y_pred = [np.argmax(p) for p in y_pred_raw]
            # Convert true targets (assuming one-hot encoded, e.g., [0, 1]) to class index
            y_true_cls = [np.argmax(y) for y in Y] 
            
            correct = sum(p == t for p, t in zip(y_pred, y_true_cls))
            accuracy = correct / len(Y)
            
            # Calculate confusion matrix
            num_classes = self.layers[-1] # The number of output neurons is the number of classes
            conf_matrix = confusion_matrix(y_true_cls, y_pred, num_classes)
            return accuracy, conf_matrix
        
        else: # Regression task
            # Flatten predictions and true targets to 1D arrays if they are single-value arrays
            y_pred_flat = [p[0] for p in y_pred_raw] 
            y_true_flat = [y[0] for y in Y] 
            
            mse_val = mse(y_true_flat, y_pred_flat)
            mae_val = mae(y_true_flat, y_pred_flat)
            rmse_val = rmse(y_true_flat, y_pred_flat)
            r2_val = r2_score(y_true_flat, y_pred_flat)
            return mse_val, mae_val, rmse_val, r2_val

# --- Metrics Functions ---
def mse(y_true, y_pred):# MSE = 1/n Σ (y - ŷ)^2
    #Calculates Mean Squared Error
    if not y_true: return 0.0
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)

def mae(y_true, y_pred): # MAE = 1/n Σ |y - ŷ|
    #Calculates Mean Absolute Error
    if not y_true: return 0.0
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)

def rmse(y_true, y_pred): # RMSE = √MSE
    #Calculates Root Mean Squared Error
    return math.sqrt(mse(y_true, y_pred))

def r2_score(y_true, y_pred):# R² = 1 - (Σ(y - ŷ)^2 / Σ(y - ȳ)^2)
    #Calculates R-squared (Coefficient of Determination)
    if not y_true: return 0.0
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) # Sum of squares of residuals
    ss_tot = sum((t - mean_y) ** 2 for t in y_true) # Total sum of squares
    
    # Handle case where ss_tot is zero (all true values are the same)
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0 # R2 is 1 if perfect prediction, else 0
    
    return 1.0 - ss_res / (ss_tot + 1e-10) # Add epsilon to avoid division by zero if ss_tot is tiny

def denormalize(y_norm, min_val, max_val):
    return y_norm * (max_val - min_val) + min_val

def confusion_matrix(y_true_cls, y_pred_cls, num_classes):
   # Confusion Matrix: ตารางนับจำนวนทายถูก/ผิดของแต่ละ class
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true_cls, y_pred_cls):
        # Ensure indices are within bounds
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t][p] += 1
    return matrix

# --- K-Fold Cross-Validation Helper ---
def k_fold_split(data, k=10): #ฟังก์ชันแบ่งข้อมูลออกเป็น k ส่วน สำหรับ K-Fold Cross-Validation
   
    # รวม input และ target เข้าด้วยกันเป็น list ของ tuple
    combined_data = list(zip(data[0], data[1]))
    random.shuffle(combined_data) # สลับข้อมูลแบบสุ่มก่อนแบ่ง
    # ขนาดของข้อมูลแต่ละ fold
    fold_size = len(combined_data) // k
    folds = []
    
    for i in range(k):
        # Determine the slice for the test fold
        test_fold = combined_data[i * fold_size : (i + 1) * fold_size]
        # The training fold is everything except the current test fold
        train_fold = combined_data[:i * fold_size] + combined_data[(i + 1) * fold_size:]
        folds.append((train_fold, test_fold))
        
    return folds

# plot ตาราง confusion matrix 
def plot_confusion_matrix(conf_matrix, accuracy, dataset_name="cross.txt"):
    conf_matrix = np.array(conf_matrix)
    plt.figure(figsize=(6,6))
    plt.imshow(conf_matrix, cmap="RdPu")
    plt.title(f"Confusion Matrix (Dataset: {dataset_name})")
    plt.colorbar()

    # ใส่ค่าตัวเลขลงในช่องแต่ละ cell
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            threshold_value = conf_matrix.max() * 0.7
            plt.text(j, i, str(conf_matrix[i, j]),
                    ha="center", va="center",
                    color="white" if conf_matrix[i, j] > threshold_value else "black")

    # เพิ่ม Accuracy ในมุมล่างขวา (relative coordinates)
    plt.gca().text(-0.05, -0.15, f"Accuracy: {accuracy*100:.2f}%",
               ha='left', va='center',
               transform=plt.gca().transAxes,
               fontsize=12, color="red", fontweight="bold")


    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()
    
def smooth_curve(points, factor=0.9):
    #ฟังก์ชันทำเส้นกราฟให้นุ่มนวล (Exponential Moving Average)
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points

all_conf_matrices = []  # เก็บ confusion matrix ของทุก fold
# --- Main Execution ---
def main():
  
    ##------------------------------------ Adjustable Parameters ------------------------------------##
    # ค่าที่ตั้งไว้เป็นค่าเริ่มต้น
    k_folds = 10 # จำนวน fold
    layer_config = {"regression":[8,16,1], "classification":[2,16,2]}   #"regression":[8,16,1], "classification":[2,16,2] main
    learning_rate = 0.05
    momentum_rate = 0.8
    max_epochs = 2000
    error_threshold = 0.0005 # หยุดฝึกถ้า error < threshold
    activation_function = 'sigmoid' # Options: 'sigmoid', 'relu', 'tanh', 'linear'
    data_type = "classification" # regression หรือ classification
    ##-----------------------------------------------------------------------------------------##

    print("--- Neural Network Configuration ---")
    # ถามผู้ใช้ว่าจะปรับ parameter เองไหม
    if input("Configure parameters manually? (y/n): ").lower() == "y":
        try:
            # ถ้ากรอกค่าใหม่ ให้เปลี่ยน parameter
            k_folds_input = input(f"Enter k-fold validation (default: {k_folds}): ")
            k_folds = int(k_folds_input) if k_folds_input else k_folds

            lr_input = input(f"Enter learning rate (default: {learning_rate}): ")
            learning_rate = float(lr_input) if lr_input else learning_rate

            momentum_input = input(f"Enter momentum rate (default: {momentum_rate}): ")
            momentum_rate = float(momentum_input) if momentum_input else momentum_rate

            epochs_input = input(f"Enter Max Epochs (default: {max_epochs}): ")
            max_epochs = int(epochs_input) if epochs_input else max_epochs

            error_thresh_input = input(f"Enter Average Error Threshold (default: {error_threshold}): ")
            error_threshold = float(error_thresh_input) if error_thresh_input else error_threshold
            
            # Validate and set data type
            data_type_input = input(f"Enter data type ('regression' or 'classification', default: {data_type}): ").lower()
            if data_type_input in ["regression", "classification"]:
                data_type = data_type_input
            else:
                print(f"Invalid data type entered. Using default: {data_type}.")

            # Validate and set activation function
            act_fn_input = input(f"Enter activation function ('sigmoid', 'relu', 'tanh', 'linear', default: {activation_function}): ").lower()
            if act_fn_input in ['sigmoid', 'relu', 'tanh', 'linear']:
                activation_function = act_fn_input
            else:
                print(f"Invalid activation function entered. Using default: {activation_function}.")

        except ValueError:
            print("Invalid input. Using default values for all parameters.")

    # แสดง config สุดท้าย
    print(f"\n--- Current Configuration ---")
    print(f"K-Fold Validation: {k_folds}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Momentum Rate: {momentum_rate}")
    print(f"Max Epochs: {max_epochs}")
    print(f"Average Error Threshold: {error_threshold}")
    print(f"Data Type: {data_type}")
    print(f"Activation Function: {activation_function}")
    print(f"Layer Configuration: {layer_config[data_type]}")

    # โหลดข้อมูล
    if data_type == "regression":
        inputs, targets, min_vals, max_vals = information_regression()
    else:
        inputs, targets = information_classification()

    # แบ่ง k-fold
    folds = k_fold_split((inputs, targets), k=k_folds)

    all_fold_errors = [] # เก็บ error history ของแต่ละ fold
    all_fold_metrics = [] # To store evaluation metrics for each fold

    # วนลูปทำ cross-validation
    for i, (train_data, evaluate_data) in enumerate(folds):
        print(f"\n--- Training Fold {i+1}/{k_folds} ---")
        
        # แยก input และ target ของ train/test evaluate
        train_inputs = [item[0] for item in train_data]
        train_targets = [item[1] for item in train_data]
        evaluate_inputs = [item[0] for item in evaluate_data]
        evaluate_targets = [item[1] for item in evaluate_data]
        # สร้าง Network ใหม่
        current_nn = Network(layer_config[data_type], learning_rate, momentum_rate, activation_function)
        
        # Train the network for the current fold
        error_history = current_nn.train(train_inputs, train_targets, max_epochs, error_threshold, verbose=True)
        all_fold_errors.append(error_history)

        # Evaluate the network on the test set of the current fold
        print(f"--- Evaluating Fold {i+1}/{k_folds} ---")
        if data_type == "classification":
            accuracy, conf_matrix = current_nn.evaluate(evaluate_inputs, evaluate_targets, task='classification')
            print(f"Test Accuracy: {accuracy:.4f}")
            print("Confusion Matrix:")
            for row in conf_matrix:
                print(row)
            all_fold_metrics.append(accuracy) # Store accuracy for classification
            all_conf_matrices.append(np.array(conf_matrix)) # เก็บ confusion matrix ของ fold นี้
            plot_confusion_matrix(conf_matrix, accuracy)
        else: # Regression
            mse_val, mae_val, rmse_val, r2_val = current_nn.evaluate(evaluate_inputs, evaluate_targets, task='regression')
            print(f"Test MSE: {mse_val:.6f}")
            print(f"Test MAE: {mae_val:.6f}")
            print(f"Test RMSE: {rmse_val:.6f}")
            print(f"Test R2 Score: {r2_val:.4f}")
            all_fold_metrics.append(mse_val) # Store MSE for regression for averaging
            
            # --- Denormalize prediction for reporting ---
            y_pred_norm = current_nn.predict(evaluate_inputs)
            y_pred_denorm = [denormalize(p[0], min_vals[-1], max_vals[-1]) for p in y_pred_norm]
            y_true_denorm = [denormalize(y[0], min_vals[-1], max_vals[-1]) for y in evaluate_targets]

            print("\nSample Denormalized Predictions (first 5):")
            for yp, yt in list(zip(y_pred_denorm, y_true_denorm))[:5]:
                    print(f"Predicted: {yp:.3f} | Actual: {yt:.3f}")

        # Plot กราฟ error ของทุก fold
        plt.figure(figsize=(10, 6))
        for i, errors in enumerate(all_fold_errors):
            smooth_errors = smooth_curve(errors, factor=0.9)  # factor 0.8–0.95 จะเนียนพอดี
            plt.plot(smooth_errors, label=f"Fold {i+1}")
        plt.title(f"Training Error (MSE) per Epoch for All Folds - {data_type.capitalize()}")
        plt.xlabel("Epoch")
        plt.ylabel("Mean Squared Error")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        # plot_confusion_matrix(conf_matrix, accuracy)


    print("\n--- K-Fold Cross-Validation Summary ---")
    print(data_type)
    if data_type == "classification":
        # คำนวณ Accuracy เฉลี่ย
        avg_accuracy = np.mean(all_fold_metrics)
        print(f"\nAverage Test Accuracy across {k_folds} folds: {avg_accuracy:.4f}")

        # รวม confusion matrix แบบ element-wise sum
        sum_conf_matrix = np.sum(all_conf_matrices, axis=0)

        # Plot confusion matrix รวม
        plot_confusion_matrix(sum_conf_matrix, avg_accuracy, dataset_name=f"{data_type} dataset")
    else:  # Regression คำนวณ MSE เฉลี่ย
        avg_mse = np.mean(all_fold_metrics)
        print(f"Average Test MSE across {k_folds} folds: {avg_mse:.6f}")

    print("\nTraining and evaluation complete.")

# Entry point of the script
if __name__ == "__main__":
    main()
