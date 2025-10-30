import numpy as np
import random
import math
import copy
import matplotlib.pyplot as plt

def load_data(data_type="regression"):
    if data_type == "regression":
        return load_regression()
    elif data_type == "classification":
        return load_classification()
    else:
        raise ValueError("Unknown data_type. Use 'regression' or 'classification'.")

def load_regression(filename='flood.txt'):
    dataset = []
    with open(filename, "r", encoding="utf-8") as file:
        lines = file.readlines()

    # อ่านข้อมูล ข้าม 2 บรรทัดแรก
    for line in lines[2:]:
        parts = line.strip().split()
        if not parts:
            continue
        try:
            row = [float(x) for x in parts]
            dataset.append(row)
        except ValueError:
            continue

    dataset = np.array(dataset)
    np.random.shuffle(dataset)

    # Normalization
    min_vals = np.min(dataset, axis=0)
    max_vals = np.max(dataset, axis=0)
    eps = 1e-8
    dataset = (dataset - min_vals) / (max_vals - min_vals + eps)

    # แยก input / output
    inputs = [row[:-1] for row in dataset]   # 8 ค่าแรก
    targets = [row[-1] for row in dataset]   # ค่าสุดท้าย

    return inputs, targets

def load_classification(filename="cross.txt"):
    dataset = []
    with open(filename, "r", encoding="utf-8") as file:
        lines = file.readlines()

    # อ่านทีละ 3 บรรทัด: ข้ามบรรทัดแรก, input, output
    for i in range(1, len(lines), 3):
        try:
            features = [float(x) for x in lines[i].strip().split()]
            labels = [float(x) for x in lines[i + 1].strip().split()]
            dataset.append(features + labels)
        except (ValueError, IndexError):
            continue

    dataset = np.array(dataset)
    np.random.shuffle(dataset)

    inputs = [row[:-2] for row in dataset]   # ตัด output 2 ค่า
    targets = [row[-2:] for row in dataset]  # output 2 ค่า

    return inputs, targets

class network:
    def __init__(self, layers, lr=0.1, momentum=0.9, activate='sigmoid'):
        self.layers = layers
        self.lr = lr
        self.momentum = momentum
        self.act_fn = activate
        self.outputs = []
        self._init_weights()
    def _init_weights(self):
        np.random.seed(42)  # For reproducibility
        self.weights = []
        self.biases = []
        self.delta_w = []
        self.delta_bias = []
        for i in range(len(self.layers)-1):
            weight = np.random.uniform(-1, 1, (self.layers[i+1], self.layers[i])) #ค่าสุ่มจากช่วง [-1, 1] เช่น จาก [2, 3, 1] ตอน i=0: w.shape = (3, 2) และตอน i=1: w.shape = (1, 3)
            bias = np.random.uniform(-1, 1, (self.layers[i+1],))
            self.weights.append(weight)
            self.biases.append(bias)
            self.delta_w.append(np.zeros_like(weight)) #ใช้ตอน backpropagation เพื่อคำนวณและอัปเดตในภายหลัง
            self.delta_bias.append(np.zeros_like(bias)) #ใช้ตอน backpropagation เพื่อคำนวณและอัปเดตในภายหลัง
    def _activate(self, x):
        if self.act_fn == 'sigmoid':
            return 1 / (1 + np.exp(-x))
        elif self.act_fn == 'relu':
            return np.maximum(0, x)
        elif self.act_fn == 'tanh':
            return np.tanh(x)
        elif self.act_fn == 'linear':
            return x

    def _activate_deriv(self, x_activated):
        if self.act_fn == 'sigmoid':
            return x_activated * (1 - x_activated)
        elif self.act_fn == 'relu':
            return np.where(x_activated > 0, 1.0, 0.0)
        elif self.act_fn == 'tanh':
            return 1 - x_activated**2
        elif self.act_fn == 'linear':
            return np.ones_like(x_activated)
    def forward(self, x):
        self.outputs = [x]
        for i in range(len(self.weights)):
            z = np.dot(self.weights[i], self.outputs[-1]) + self.biases[i]
            a = self._activate(z)
            self.outputs.append(a)

    def backward(self, y_true):
        grads = [None] * len(self.weights)
        error = y_true - self.outputs[-1]
        delta = error * self._activate_deriv(self.outputs[-1])
        for i in reversed(range(len(self.weights))):
            grads[i] = delta
            self.delta_w[i] = self.momentum * self.delta_w[i] + self.lr * np.outer(delta, self.outputs[i])
            self.delta_bias[i] = self.momentum * self.delta_bias[i] + self.lr * delta
            self.weights[i] += self.delta_w[i]
            self.biases[i] += self.delta_bias[i]
            if i != 0:
                delta = np.dot(self.weights[i].T, delta) * self._activate_deriv(self.outputs[i])
        return np.mean(error**2)
    
    def train(self, inputs, targets, max_epochs=10000, error_threshold=0.001):
        epoch = 0
        error_history = []
        avg_error = float('inf')  # เริ่มต้นให้ค่า error สูงไว้ก่อน

        while epoch < max_epochs and avg_error > error_threshold:
            total_error = 0
            for x, y in zip(inputs, targets):
                self.forward(x)
                total_error += self.backward(y)

            avg_error = total_error / len(inputs)
            error_history.append(avg_error)
            epoch += 1
            print(f"Epoch = {epoch} | Avg Error = {avg_error:.6f}")
   
    def predict(self, X, task='classification'):
        predictions = []
        for x in X:
            self.forward(x)
            predictions.append(self.outputs[-1])
        if task == 'classification':
            return [np.argmax(p) for p in predictions]
        else:
            return [p[0] for p in predictions]

    def evaluate(self, X, Y, task='classification'):
        y_pred = self.predict(X, task)
        if task == 'classification':
            y_true = [np.argmax(y) for y in Y]
            correct = sum(p == t for p, t in zip(y_pred, y_true))
            return correct / len(Y)
        else:
            mse = np.mean([(yp - yt[0])**2 for yp, yt in zip(y_pred, Y)])
            return mse
        

# === Metrics ===
def mse(y_true, y_pred):
    if not y_true: return 0.0
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)

def mae(y_true, y_pred):
    if not y_true: return 0.0
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)

def rmse(y_true, y_pred):
        return math.sqrt(mse(y_true, y_pred))

def r2_score(y_true, y_pred):
    if not y_true: return 0.0
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_y) ** 2 for t in y_true)
    return 1.0 - ss_res / (ss_tot + 1e-10) if ss_tot != 0.0 else (1.0 if ss_res == 0.0 else 0.0)

def confusion_matrix(y_true_cls, y_pred_cls, num_classes):
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true_cls, y_pred_cls):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t][p] += 1
    return matrix


def k_fold_validation(dataset, k = 10):
        evaluate = []
        train = []
        for i in range(0, k*int(len(dataset)*k/100), int(len(dataset)*k/100)):
            evaluate.append(dataset[i:int(i+len(dataset)*k/100)])
            train.append(dataset[:i] + dataset[int(i+len(dataset)*k/100):])
        return train, evaluate
    

def main():
    
    ##------------------------------------ สำหรับแก้ไขค่าต่างๆ ------------------------------------##
    k = 10 # กำหนด k-fold-validation
    layer = {"regression":[8,16,1], "classification":[2,16,2]}  # [input, hidden, output] โดย hidden สร้างได้หลาย layer เช่น [2,16,16,2]
    lr = 0.3
    momentum_rate = 0.8
    max_Epoch = 1000
    avg_error = 0.001
    activation_function = 'sigmoid' # activation_function = 'sigmoid' or 'relu' or 'tanh' or 'linear'
    data_type = "classification" # data_type = "regression" or "classification
    ##-----------------------------------------------------------------------------------------##

    if input("เปลี่ยน value? (y/n): ").lower() == "y":
        in_k = input("ใส่ k-fold-validation: ")
        k = int(in_k) if in_k != "" else k
        lr_k = input("ใส่ lr: ")
        lr = float(lr_k) if lr_k != "" else lr
        momentum_rate_k = input("ใส่ momentum rate: ")
        momentum_rate = float(momentum_rate_k) if momentum_rate_k != "" else momentum_rate
        max_Epoch_k = input("ใส่ Max Epoch: ")
        max_Epoch = int(max_Epoch_k) if max_Epoch_k != "" else max_Epoch
        avg_error_k = input("ใส่ avg error: ")
        avg_error = float(avg_error_k) if avg_error_k != "" else avg_error
        data_type = input("ใส่ data type: ")
        if data_type != "regression" and data_type != "classification":
            data_type = "classification"

    print(f"k-fold-validation = {k}")
    print(f"learning rate = {lr}")
    print(f"momentum rate = {momentum_rate}")
    print(f"Max Epoch = {max_Epoch}")
    print(f"avg error = {avg_error}")
    print(f"data type = {data_type}")
    
    inputs, targets = load_data(data_type)
    inputs_train, inputs_evaluate = k_fold_validation(inputs, k)
    targets_train, targets_evaluate = k_fold_validation(targets, k)
    
    NeuronNetwork = network(layer[data_type], lr, momentum_rate, activation_function) 
    
    # ทดสอบโมเดลแบบ cross validation
    for i in range(len(inputs_train)):
        plt.figure(i+1)
        nn_copy = copy.deepcopy(NeuronNetwork)
        nn_copy.train(inputs_train[i], targets_train[i], max_epochs=max_Epoch, error_threshold=avg_error)
        nn_copy.evaluate(inputs_evaluate[i], targets_evaluate[i], type=data_type)
    plt.show()    
    

if __name__ == "__main__":
    main()
