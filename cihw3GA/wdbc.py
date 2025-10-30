import numpy as np
import random
import csv

class MLP:
    # Multilayer Perceptron Neural Network
    def __init__(self, input_size, hidden, output_size):
        # input_size คือ จำนวนฟีเจอร์ขาเข้า
        # hidden: list ของจำนวน nodes ในแต่ละ hidden layer เช่น [10, 5]
        # output_size คือ จำนวนโหนดเอาต์พุต (ที่นี่ = 1 สำหรับ binary)
        self.layers = [input_size] + hidden + [output_size]
        self.weights = []
        self.biases = []
        
        # สร้าง weights และ biases สำหรับแต่ละ layer
        for i in range(len(self.layers) - 1):
            w = np.random.randn(self.layers[i], self.layers[i+1]) * 0.5
            b = np.random.randn(self.layers[i+1]) * 0.5
            self.weights.append(w)
            self.biases.append(b)
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def forward(self, X):
        activation = X
        for i in range(len(self.weights)):
            z = np.dot(activation, self.weights[i]) + self.biases[i]
            activation = self.sigmoid(z)
        return activation
    
    def predict(self, X):
        output = self.forward(X)
        return (output > 0.5).astype(int).flatten()
    
    def get_weights_flat(self):
        flat = []
        for w in self.weights:
            flat.extend(w.flatten())
        for b in self.biases:
            flat.extend(b.flatten())
        return np.array(flat)
    
    def set_weights_flat(self, flat_weights):
        idx = 0
        for i in range(len(self.weights)):
            w_shape = self.weights[i].shape
            w_size = w_shape[0] * w_shape[1]
            self.weights[i] = flat_weights[idx:idx+w_size].reshape(w_shape)
            idx += w_size
        
        for i in range(len(self.biases)):
            b_size = len(self.biases[i])
            self.biases[i] = flat_weights[idx:idx+b_size]
            idx += b_size


class GeneticAlgorithm:
    def __init__(self, population_size, mutation_rate, crossover_rate):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
    
    def populations(self, mlp_template):
        population = []
        for _ in range(self.population_size):
            mlp = MLP(mlp_template.layers[0], 
                     mlp_template.layers[1:-1], 
                     mlp_template.layers[-1])
            population.append(mlp)
        return population
    
    def fitness(self, mlp, X, y):
        predictions = mlp.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy
    
    def selection(self, population, fitnesses, num_parents):
        parents = []
        for _ in range(num_parents):
            # สุ่มเลือก 3 ตัวแล้วเอาที่ดีที่สุด
            tournament_idx = random.sample(range(len(population)), 3)
            tournament_fitness = [fitnesses[i] for i in tournament_idx]
            winner_idx = tournament_idx[np.argmax(tournament_fitness)]
            parents.append(population[winner_idx])
        return parents
    
    def crossover(self, parent1, parent2):
        if random.random() > self.crossover_rate:
            return parent1, parent2
        
        weights1 = parent1.get_weights_flat()
        weights2 = parent2.get_weights_flat()
        
        point = random.randint(1, len(weights1) - 1)
        
        child1_weights = np.concatenate([weights1[:point], weights2[point:]])
        child2_weights = np.concatenate([weights2[:point], weights1[point:]])
        
        child1 = MLP(parent1.layers[0], parent1.layers[1:-1], parent1.layers[-1])
        child2 = MLP(parent2.layers[0], parent2.layers[1:-1], parent2.layers[-1])
        
        child1.set_weights_flat(child1_weights)
        child2.set_weights_flat(child2_weights)
        
        return child1, child2
    
    def mutations(self, mlp):
        weights = mlp.get_weights_flat()
        for i in range(len(weights)):
            if random.random() < self.mutation_rate:
                weights[i] += np.random.randn() * 0.5
        mlp.set_weights_flat(weights)
        return mlp
    
    def evolution(self, population, X, y, generations, print_interval=100):
        best_fitness_history = []
        
        for gen in range(generations):
            fitnesses = [self.fitness(mlp, X, y) for mlp in population]
            
            best_fitness = max(fitnesses)
            best_fitness_history.append(best_fitness)
            
            if gen % print_interval == 0:
                print(f"Generation {gen}: Best Fitness = {best_fitness:.4f}")
            
            # choose parents
            num_parents = self.population_size // 2
            parents = self.selection(population, fitnesses, num_parents)
            
            # create offspring
            offspring = []
            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    child1, child2 = self.crossover(parents[i], parents[i+1])
                    offspring.extend([child1, child2])
            
            # Mutation
            offspring = [self.mutations(child) for child in offspring]
            
            # Elitism เก็บตัวที่ดีที่สุดไว้
            best_idx = np.argmax(fitnesses)
            elite = population[best_idx]
            
            # new population 
            population = [elite] + offspring[:self.population_size-1]
        
        # last generation
        if (generations - 1) % print_interval != 0:
            fitnesses = [self.fitness(mlp, X, y) for mlp in population]
            best_fitness = max(fitnesses)
            print(f"Generation {generations-1}: Best Fitness = {best_fitness:.4f}")
        
        # หา best individual
        fitnesses = [self.fitness(mlp, X, y) for mlp in population]
        best_idx = np.argmax(fitnesses)
        
        return population[best_idx], best_fitness_history

def load_wdbc_data(filename):
    data = []
    labels = []
    
    try:
        with open(filename, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 32:
                    # ข้าม ID (column 0)
                    # เอา label (column 1): M=1, B=0
                    label = 1 if row[1] == 'M' else 0
                    labels.append(label)
                    
                    # เอา features (columns 2-31)
                    features = [float(x) for x in row[2:32]]
                    data.append(features)
    except FileNotFoundError:
        print(f"ไม่พบไฟล์ {filename}")
    
    return np.array(data), np.array(labels)

def normalize_data(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1  # ป้องกันหารด้วย 0
    return (X - mean) / std


def k_fold_split(X, y, k=10):
    n_samples = len(X)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    fold_size = n_samples // k
    folds = []
    
    for i in range(k):
        start = i * fold_size
        end = start + fold_size if i < k - 1 else n_samples
        test_idx = indices[start:end]
        train_idx = np.concatenate([indices[:start], indices[end:]])
        folds.append((train_idx, test_idx))
    
    return folds

def cross_validation(X, y, hidden, population_size=50, 
                     mutation_rate=0.1, crossover_rate=0.8, 
                     generations=100, k=10, print_interval=100):
    #10 fold validadtion
    folds = k_fold_split(X, y, k)
    accuracies = []
    
    print(f"\n{'='*60}")
    print(f"Testing architecture: Input(30) -> {hidden} -> Output(1)")
    print(f"{'='*60}")
    
    for fold_num, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_num + 1}/{k} ---")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # สร้าง MLP
        mlp = MLP(input_size=30, hidden=hidden, output_size=1)
        
        # สร้าง GA
        ga = GeneticAlgorithm(population_size, mutation_rate, crossover_rate)
        
        # Train
        population = ga.populations(mlp)
        best_mlp, history = ga.evolution(population, X_train, y_train, generations, print_interval)
        
        # Test
        predictions = best_mlp.predict(X_test)
        accuracy = np.mean(predictions == y_test)
        accuracies.append(accuracy)
        
        print(f"Test Accuracy: {accuracy:.4f}")
    
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    print(f"\n{'='*60}")
    print(f"Results for {hidden}:")
    print(f"Mean Accuracy: {mean_acc:.4f} (+/- {std_acc:.4f})")
    print(f"{'='*60}\n")
    
    return mean_acc, std_acc, accuracies


def main():
    print("MLP Training with Genetic Algorithm")
    print("Wisconsin Diagnostic Breast Cancer Dataset")
    print("="*60)
    
    # โหลดข้อมูล
    X, y = load_wdbc_data('wdbc.data.txt')
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Class distribution: M={np.sum(y)}, B={len(y)-np.sum(y)}")

    # Normalize
    X = normalize_data(X)
    
    # ทดสอบหลาย architectures
    architectures = [
        [10],           # 1 hidden layer, 10 nodes
        [20],           # 1 hidden layer, 20 nodes
        [10, 5],        # 2 hidden layers, 10 and 5 nodes
        [15, 10],       # 2 hidden layers, 15 and 10 nodes
    ]
    
    results = []
    
    # พารามิเตอร์ของ GA
    population_size = 100
    mutation_rate = 0.1
    crossover_rate = 0.8
    generations = 500  # เพิ่ม generations เพื่อทดสอบ
    print_interval = 100  # พิมพ์ทุกๆ 100 generations
    
    for arch in architectures:
        mean_acc, std_acc, fold_accs = cross_validation(
            X, y, arch, 
            population_size=population_size,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
            generations=generations,
            k=10,
            print_interval=print_interval
        )
        results.append({
            'architecture': arch,
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc,
            'fold_accuracies': fold_accs
        })
    
    # สรุปผล
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    for r in results:
        print(f"Architecture {r['architecture']}: "
              f"{r['mean_accuracy']:.4f} (+/- {r['std_accuracy']:.4f})")
    
    # หา best architecture
    best_result = max(results, key=lambda x: x['mean_accuracy'])
    print(f"\nBest Architecture: {best_result['architecture']}")
    print(f"Best Accuracy: {best_result['mean_accuracy']:.4f} "
          f"(+/- {best_result['std_accuracy']:.4f})")


if __name__ == "__main__":
    main()