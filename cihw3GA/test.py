# -*- coding: utf-8 -*-
# Simple MLP trained by Genetic Algorithm on WDBC
# Allowed libs only: numpy, random, csv

import numpy as np
import random
import csv

# ---------------- Data ----------------

def load_wdbc_data():
    """โหลด WDBC: คอลัมน์ 0=ID (ทิ้ง), 1=label (M/B), 2..31 = 30 features"""
    for fname in ["wdbc.data", "wdbc.data.txt"]:
        try:
            X, y = [], []
            with open(fname, "r", newline="") as f:
                r = csv.reader(f)
                for row in r:
                    if len(row) >= 32:
                        label = 1 if row[1].strip() == "M" else 0
                        feats = [float(v) for v in row[2:32]]
                        X.append(feats)
                        y.append(label)
            X = np.array(X, dtype=float)
            y = np.array(y, dtype=int)
            if len(X) > 0:
                print(f"Loaded '{fname}'")
                return X, y
        except FileNotFoundError:
            continue
    raise FileNotFoundError("ไม่พบไฟล์ wdbc.data หรือ wdbc.data.txt")

def normalize_data(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd

def k_fold_split(X, y, k=10, seed=42):
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    fold_sizes = [n // k] * k
    for i in range(n % k):
        fold_sizes[i] += 1
    folds = []
    start = 0
    for fs in fold_sizes:
        end = start + fs
        test_idx = idx[start:end]
        train_idx = np.concatenate([idx[:start], idx[end:]])
        folds.append((train_idx, test_idx))
        start = end
    return folds

# ---------------- MLP ----------------

class MLP:
    """Multilayer Perceptron (sigmoid) เอาต์พุต 1 นิวรอนสำหรับ binary"""
    def __init__(self, input_size, hidden, output_size=1):
        self.layers = [input_size] + list(hidden) + [output_size]
        self.weights = []
        self.biases = []
        for i in range(len(self.layers) - 1):
            fan_in, fan_out = self.layers[i], self.layers[i + 1]
            limit = np.sqrt(6.0 / (fan_in + fan_out))  # Xavier-like
            W = np.random.uniform(-limit, limit, size=(fan_in, fan_out))
            b = np.random.uniform(-0.1, 0.1, size=(fan_out,))
            self.weights.append(W)
            self.biases.append(b)

    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, X):
        a = X
        for W, b in zip(self.weights, self.biases):
            a = self.sigmoid(a @ W + b)
        return a  # shape (N, 1)

    def predict(self, X):
        out = self.forward(X).ravel()
        return (out > 0.5).astype(int)

    # ---- flatten/set for GA ----
    def get_weights_flat(self):
        flat = []
        for W in self.weights:
            flat.append(W.ravel())
        for b in self.biases:
            flat.append(b.ravel())
        return np.concatenate(flat)

    def set_weights_flat(self, flat_weights):
        idx = 0
        for i in range(len(self.weights)):
            r, c = self.weights[i].shape
            sz = r * c
            self.weights[i] = flat_weights[idx:idx + sz].reshape(r, c)
            idx += sz
        for i in range(len(self.biases)):
            c = self.biases[i].shape[0]
            self.biases[i] = flat_weights[idx:idx + c]
            idx += c

# ---------------- GA ----------------

class GeneticAlgorithm:
    """Tournament selection (k=3), one-point crossover, Gaussian mutation, elitism=1"""
    def __init__(self, population_size=60, mutation_rate=0.1, crossover_rate=0.8, mut_sigma=0.5, tournament_k=3):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.mut_sigma = mut_sigma
        self.tournament_k = tournament_k

    def populations(self, mlp_template: MLP):
        pop = []
        for _ in range(self.population_size):
            m = MLP(mlp_template.layers[0], mlp_template.layers[1:-1], mlp_template.layers[-1])
            pop.append(m)
        return pop

    @staticmethod
    def fitness(mlp: MLP, X, y):
        pred = mlp.predict(X)
        return float((pred == y).mean())

    def selection(self, population, fitnesses, num_parents):
        parents = []
        n = len(population)
        for _ in range(num_parents):
            best_idx = None
            best_fit = -1.0
            for __ in range(self.tournament_k):
                j = random.randrange(n)
                if fitnesses[j] > best_fit:
                    best_fit = fitnesses[j]
                    best_idx = j
            parents.append(population[best_idx])
        return parents

    def crossover(self, p1: MLP, p2: MLP):
        if random.random() > self.crossover_rate:
            # clone
            c1 = MLP(p1.layers[0], p1.layers[1:-1], p1.layers[-1])
            c2 = MLP(p2.layers[0], p2.layers[1:-1], p2.layers[-1])
            c1.set_weights_flat(p1.get_weights_flat())
            c2.set_weights_flat(p2.get_weights_flat())
            return c1, c2

        a = p1.get_weights_flat()
        b = p2.get_weights_flat()
        L = min(len(a), len(b))
        cut = random.randint(1, L - 1)
        c1_vec = np.concatenate([a[:cut], b[cut:]])
        c2_vec = np.concatenate([b[:cut], a[cut:]])
        c1 = MLP(p1.layers[0], p1.layers[1:-1], p1.layers[-1])
        c2 = MLP(p2.layers[0], p2.layers[1:-1], p2.layers[-1])
        c1.set_weights_flat(c1_vec)
        c2.set_weights_flat(c2_vec)
        return c1, c2

    def mutations(self, mlp: MLP):
        v = mlp.get_weights_flat()
        mask = np.random.rand(v.size) < self.mutation_rate
        if mask.any():
            v[mask] += np.random.normal(0.0, self.mut_sigma, size=mask.sum())
        mlp.set_weights_flat(v)
        return mlp

    def evolution(self, population, X, y, generations=200, print_interval=50):
        best_fitness_history = []
        for gen in range(generations):
            fits = np.array([self.fitness(ind, X, y) for ind in population])
            best_idx = int(np.argmax(fits))
            best_fit = float(fits[best_idx])
            best_fitness_history.append(best_fit)
            if gen % print_interval == 0:
                print(f"Generation {gen}: Best Fitness = {best_fit:.4f}")

            elite = population[best_idx]

            # parents
            parents = self.selection(population, fits, self.population_size // 2)

            # offspring
            children = []
            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    c1, c2 = self.crossover(parents[i], parents[i + 1])
                    children.append(self.mutations(c1))
                    children.append(self.mutations(c2))

            # next generation
            population = [elite] + children[:self.population_size - 1]

        if (generations - 1) % print_interval != 0:
            fits = np.array([self.fitness(ind, X, y) for ind in population])
            print(f"Generation {generations-1}: Best Fitness = {float(fits.max()):.4f}")

        fits = np.array([self.fitness(ind, X, y) for ind in population])
        best_idx = int(np.argmax(fits))
        return population[best_idx], best_fitness_history

# --------------- Cross-Validation & Runner ---------------

def cross_validation(X, y, hidden, population_size=60, mutation_rate=0.1, crossover_rate=0.8,
                     generations=200, k=10, print_interval=50, seed=42):
    folds = k_fold_split(X, y, k=k, seed=seed)
    accs = []

    print(f"\n{'='*60}")
    print(f"Testing architecture: Input(30) -> {hidden} -> Output(1)")
    print(f"{'='*60}")

    for i, (tr_idx, te_idx) in enumerate(folds, start=1):
        print(f"\n--- Fold {i}/{k} ---")
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xte, yte = X[te_idx], y[te_idx]

        mlp_tmpl = MLP(30, hidden, 1)
        ga = GeneticAlgorithm(population_size, mutation_rate, crossover_rate)

        pop = ga.populations(mlp_tmpl)
        best_mlp, _ = ga.evolution(pop, Xtr, ytr, generations, print_interval)

        pred = best_mlp.predict(Xte)
        acc = float((pred == yte).mean())
        accs.append(acc)
        print(f"Test Accuracy: {acc:.4f}")

    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs))
    print(f"\n{'='*60}")
    print(f"Results for {hidden}:")
    print(f"Mean Accuracy: {mean_acc:.4f} (+/- {std_acc:.4f})")
    print(f"{'='*60}\n")

    return mean_acc, std_acc, accs

def main():
    print("MLP Training with Genetic Algorithm")
    print("Wisconsin Diagnostic Breast Cancer Dataset (WDBC)")
    print("="*60)

    X, y = load_wdbc_data()
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Class distribution: M={int(y.sum())}, B={int(len(y)-y.sum())}")

    X = normalize_data(X)

    architectures = [
        [10],        # 1 hidden layer, 10 nodes
        [20],        # 1 hidden layer, 20 nodes
        [10, 5],     # 2 hidden layers, 10 and 5 nodes
        [15, 10],    # 2 hidden layers, 15 and 10 nodes
    ]

    population_size = 60
    mutation_rate = 0.1
    crossover_rate = 0.8
    generations = 200
    print_interval = 50

    results = []
    for arch in architectures:
        mean_acc, std_acc, fold_accs = cross_validation(
            X, y, arch,
            population_size=population_size,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
            generations=generations,
            k=10,
            print_interval=print_interval,
            seed=42
        )
        results.append({
            'architecture': arch,
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc,
            'fold_accuracies': fold_accs
        })

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    for r in results:
        print(f"Architecture {r['architecture']}: {r['mean_accuracy']:.4f} (+/- {r['std_accuracy']:.4f})")

    best_result = max(results, key=lambda x: x['mean_accuracy'])
    print(f"\nBest Architecture: {best_result['architecture']}")
    print(f"Best Accuracy: {best_result['mean_accuracy']:.4f} "
          f"(+/- {best_result['std_accuracy']:.4f})")

if __name__ == "__main__":
    main()
