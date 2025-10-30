import random
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(output):
    return output * (1 - output)

class MLP:
    def __init__(self, layers, learning_rate=0.3, momentum=0.5):
        self.layers = layers
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weights = []
        self.prev_deltas = []

        for i in range(len(layers) - 1):
            weight = [[random.uniform(-1, 1) for _ in range(layers[i] + 1)] for _ in range(layers[i+1])]
            delta = [[0] * (layers[i] + 1) for _ in range(layers[i+1])]
            self.weights.append(weight)
            self.prev_deltas.append(delta)

    def forward(self, inputs):
        activations = [inputs[:]]
        for layer_weights in self.weights:
            inputs = inputs + [1.0]  # bias
            outputs = []
            for node_weights in layer_weights:
                total = sum(w * i for w, i in zip(node_weights, inputs))
                outputs.append(sigmoid(total))
            activations.append(outputs)
            inputs = outputs
        return activations

    def backward(self, activations, target):
        deltas = []
        error = [target[i] - activations[-1][i] for i in range(len(target))]
        delta = [error[i] * sigmoid_derivative(activations[-1][i]) for i in range(len(error))]
        deltas.append(delta)

        for l in range(len(self.layers) - 2, 0, -1):
            delta_next = deltas[-1]
            weights = self.weights[l]
            delta_current = []
            for i in range(self.layers[l]):
                error = sum(weights[k][i] * delta_next[k] for k in range(len(delta_next)))
                delta_current.append(error * sigmoid_derivative(activations[l][i]))
            deltas.append(delta_current)
        deltas.reverse()

        for l in range(len(self.weights)):
            inputs = activations[l] + [1.0]
            for j in range(len(self.weights[l])):
                for i in range(len(inputs)):
                    change = self.learning_rate * deltas[l][j] * inputs[i]
                    self.weights[l][j][i] += change + self.momentum * self.prev_deltas[l][j][i]
                    self.prev_deltas[l][j][i] = change

    def train(self, X, Y, epochs=100):
        for _ in range(epochs):
            for x, y in zip(X, Y):
                a = self.forward(x)
                self.backward(a, y)

    def predict(self, x):
        return self.forward(x)[-1]
