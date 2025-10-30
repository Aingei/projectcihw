def load_cross_pat(filename):
    X, Y = [], []
    with open(filename, 'r') as f:
        lines = f.readlines()
        for i in range(len(lines)):
            if lines[i].startswith("p"):
                x = list(map(float, lines[i+1].strip().split()))
                y = list(map(int, lines[i+2].strip().split()))
                X.append(x)
                Y.append(y)
    return X, Y
