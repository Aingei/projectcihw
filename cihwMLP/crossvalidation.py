import random


def k_fold_split(X, Y, k=10):
    data = list(zip(X, Y))
    random.shuffle(data)
    fold_size = len(data) // k
    return [data[i*fold_size:(i+1)*fold_size] for i in range(k)]
