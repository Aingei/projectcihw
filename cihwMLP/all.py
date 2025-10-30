import math
import random

# Sigmoid และ Derivative
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(output):
    return output * (1 - output)

# สร้าง Neural Network ด้วยจำนวนชั้น และโหนด
def create_network(num_inputs, hidden_sizes, num_outputs):
    layers = []
    input_size = num_inputs

    for hidden_size in hidden_sizes:
        layer = [{'weights': [random.uniform(-1, 1) for _ in range(input_size + 1)]} for _ in range(hidden_size)]
        layers.append(layer)
        input_size = hidden_size

    output_layer = [{'weights': [random.uniform(-1, 1) for _ in range(input_size + 1)]} for _ in range(num_outputs)]
    layers.append(output_layer)
    return layers

# Feed Forward
def forward_propagate(network, row):
    inputs = row
    for layer in network:
        new_inputs = []
        for neuron in layer:
            activation = neuron['weights'][-1]  # bias
            for i in range(len(neuron['weights']) - 1):
                activation += neuron['weights'][i] * inputs[i]
            neuron['output'] = sigmoid(activation)
            new_inputs.append(neuron['output'])
        inputs = new_inputs
    return inputs

# Backward Propagation
def backward_propagate_error(network, expected):
    for i in reversed(range(len(network))):
        layer = network[i]
        errors = []

        if i == len(network) - 1:  # Output layer
            for j in range(len(layer)):
                neuron = layer[j]
                errors.append(expected[j] - neuron['output'])
        else:  # Hidden layers
            for j in range(len(layer)):
                error = 0.0
                for neuron in network[i + 1]:
                    error += neuron['weights'][j] * neuron['delta']
                errors.append(error)

        for j in range(len(layer)):
            neuron = layer[j]
            neuron['delta'] = errors[j] * sigmoid_derivative(neuron['output'])

# Update weights with momentum
def update_weights(network, row, l_rate, momentum, prev_updates):
    inputs = row
    for i in range(len(network)):
        if i != 0:
            inputs = [neuron['output'] for neuron in network[i - 1]]
        for j in range(len(network[i])):
            neuron = network[i][j]
            for k in range(len(inputs)):
                delta = l_rate * neuron['delta'] * inputs[k]
                if (i, j, k) in prev_updates:
                    delta += momentum * prev_updates[(i, j, k)]
                neuron['weights'][k] += delta
                prev_updates[(i, j, k)] = delta
            # Bias
            delta = l_rate * neuron['delta']
            if (i, j, 'bias') in prev_updates:
                delta += momentum * prev_updates[(i, j, 'bias')]
            neuron['weights'][-1] += delta
            prev_updates[(i, j, 'bias')] = delta

# Train Network
def train_network(network, train_X, train_Y, l_rate, momentum, n_epoch):
    prev_updates = {}
    for epoch in range(n_epoch):
        for i in range(len(train_X)):
            outputs = forward_propagate(network, train_X[i])
            backward_propagate_error(network, train_Y[i])
            update_weights(network, train_X[i], l_rate, momentum, prev_updates)

# Predict
def predict(network, row):
    outputs = forward_propagate(network, row)
    return outputs.index(max(outputs))  # สำหรับ multi-class

# Confusion Matrix
def confusion_matrix(y_true, y_pred, num_classes):
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix

# Split into k folds
def k_fold_split(X, Y, k=10):
    data = list(zip(X, Y))
    random.shuffle(data)
    folds = [[] for _ in range(k)]
    for idx, item in enumerate(data):
        folds[idx % k].append(item)
    return folds

# โหลด cross.pat
def load_cross_pat(filename="cross.pat"):
    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]
    data = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("p"):
            input_line = list(map(float, lines[i + 1].split()))
            output_line = list(map(int, lines[i + 2].split()))
            data.append((input_line, output_line))
            i += 3
        else:
            i += 1
    X, Y = zip(*data)
    return list(X), list(Y)

# MAIN
def main():
    X, Y = load_cross_pat()
    num_inputs = len(X[0])
    num_outputs = len(Y[0])
    hidden_sizes = [5]
    learning_rate = 0.5
    momentum = 0.9
    epochs = 500

    folds = k_fold_split(X, Y, k=10)

    y_true_all = []
    y_pred_all = []

    for i in range(10):
        test = folds[i]
        train = [item for s in folds[:i] + folds[i+1:] for item in s]

        if not train or not test:
            print(f"Fold {i}: Skipped due to empty train or test")
            continue

        train_X, train_Y = zip(*train)
        test_X, test_Y = zip(*test)

        network = create_network(num_inputs, hidden_sizes, num_outputs)
        train_network(network, train_X, train_Y, learning_rate, momentum, epochs)

        for x, y in zip(test_X, test_Y):
            pred = predict(network, x)
            actual = y.index(1)
            y_pred_all.append(pred)
            y_true_all.append(actual)

    if not y_true_all:
        print("No test data processed. Check your cross.pat or k-fold logic.")
        return

    matrix = confusion_matrix(y_true_all, y_pred_all, num_outputs)

    print("Confusion Matrix:")
    print("               Pred 0    Pred 1")
    print("Actual 0{:>12}{:>9}".format(matrix[0][0], matrix[0][1]))
    print("Actual 1{:>12}{:>9}".format(matrix[1][0], matrix[1][1]))

    correct = sum(matrix[i][i] for i in range(num_outputs))
    total = sum(sum(row) for row in matrix)
    print(f"\nAccuracy: {correct / total:.2f}")


if __name__ == "__main__":
    main()
