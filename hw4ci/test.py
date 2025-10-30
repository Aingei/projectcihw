# ============================== Core Imports ==============================
import numpy as np
import pandas as pd

# ============================== Data Loader ===============================
def load_excel_data(file_path):
    """
    Load AirQualityUCI.xlsx and select specific attributes.
    Input : file_path
    Output: ndarray (N, 9) = 8 inputs + 1 target (Benzene)

    Columns:
      Inputs : 3, 6, 8, 10, 11, 12, 13, 14
      Target : 5
    """
    df  = pd.read_excel(file_path, engine="openpyxl")
    mat = df.to_numpy(copy=False)
    cols = (3, 6, 8, 10, 11, 12, 13, 14, 5)
    # vectorized column selection 
    return np.column_stack([mat[:, c] for c in cols]).astype(float, copy=False)


# ============================== Small Utils ===============================
def MAE(true_Y, pred_Y):
    t = np.asarray(true_Y, dtype=float)
    p = np.asarray(pred_Y, dtype=float)
    return float(np.mean(np.abs(t - p)))

def normalize(data, value):
    d = np.asarray(data, dtype=float)
    v = np.asarray(value, dtype=float)
    mn, mx = np.min(d), np.max(d)
    return (v - mn) / (mx - mn)

def denormalize(data, value):
    d = np.asarray(data, dtype=float)
    v = np.asarray(value, dtype=float)
    mn, mx = np.min(d), np.max(d)
    return v * (mx - mn) + mn

def k_fold_s(data, fold, k):
    """
    สุ่มสลับข้อมูล -> แบ่งเป็น k ส่วน -> fold เป็น test, ที่เหลือเป็น train
    """
    rng = np.random.default_rng()
    rng.shuffle(data)  # แทน np.random.shuffle
    X, Y = data[:, :-1], data[:, -1]
    Xs, Ys = np.array_split(X, k), np.array_split(Y, k)
    X_test, Y_test = Xs[fold], Ys[fold]
    X_train = np.concatenate([Xs[i] for i in range(k) if i != fold], axis=0)
    Y_train = np.concatenate([Ys[i] for i in range(k) if i != fold], axis=0)
    return X_train, Y_train, X_test, Y_test

def create_new_data(data, look_ahead):
    """
    Shift target forward by 24*look_ahead hours, then trim the tail.
    Output keeps shape (N-steps, 9)
    """
    steps = 24 * int(look_ahead)
    X = data[:, :-1]
    y = data[:, -1]
    y_future = np.roll(y, -steps)
    out = np.concatenate([X, y_future.reshape(-1, 1)], axis=1)
    return out[:-steps]


# ============================== MLP Model =================================
class MLP:
    """
    โครงข่ายประสาทเทียมแบบง่าย (Multi-Layer Perceptron)
    - size_lay: เช่น [8, 16, 1]
    - ใช้ Sigmoid ทุกชั้น (รวมเอาต์พุต)
    - อินเตอร์เฟซคงเดิม: forwardpropa(X) -> scalar A[0,0]
    """
    def __init__(self, size_lay):
        self.size_lay  = list(size_lay)
        self.parameters = self._init_weights()

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def _init_weights(self):
        """
        Initialize weight and bias for each layer
        - เก็บเป็น object-array shape (L, 2): [ [W0,b0], [W1,b1], ... ]
        """
        rng  = np.random.default_rng()
        L    = len(self.size_lay) - 1
        pack = np.empty((L, 2), dtype=object)
        for i in range(L):
            fin, fout = self.size_lay[i], self.size_lay[i + 1]
            W = rng.standard_normal((fin, fout)) / np.sqrt(max(1, fin))
            b = np.zeros((1, fout), dtype=float)
            pack[i, 0], pack[i, 1] = W, b
        return pack

    def forwardpropa(self, X):
        """
        ทำ forward pass ทีละตัวอย่าง (X shape: (D,) หรือ (1,D))
        คืนค่าเป็นสเกลาร์ช่องแรกของเอาต์พุตชั้นสุดท้าย 
        """
        A = X.reshape(1, -1) if X.ndim == 1 else X
        for (W, b) in self.parameters:
            A = self._sigmoid(A @ W + b)
        return float(A[0, 0])


# ============================== PSO Trainer ===============================
class PSO:
    """
    Particle Swarm Optimization (PSO) สำหรับจูนพารามิเตอร์ของ MLP
    - objective = MAE(normalize(Y, Y), preds)
    """
    def __init__(self, mlp, X, Y, particles, c1, c2, inertia, max_iter, ndays, fold):
        # refs
        self.mlp = mlp
        self.X = np.asarray(X, dtype=float)
        self.Y = np.asarray(Y, dtype=float).reshape(-1)

        # swarm hyperparams
        self.particles = int(particles)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.inertia = float(inertia)
        self.max_iter = int(max_iter)

        # meta for logging
        self.ndays = ndays
        self.fold  = fold

        # histories (ชื่อเดิม)
        self.best_values = []
        self.best_iters  = []

        # ตรวจเงื่อนไขเดิม
        self._check_coefficients()

    # ---------- เดิม: ใช้ชื่อเดิมเพื่อคง API ----------
    def _check_coefficients(self):
        if self.c1 + self.c2 > 4:
            raise ValueError("Sum of c1 and c2 must not exceed 4")

    def _objective(self, params):
        # เหมือนเดิม: set params -> predict -> MAE(normalize(Y,Y), preds)
        self.mlp.parameters = params
        preds = [self.mlp.forwardpropa(x) for x in self.X]
        return MAE(normalize(self.Y, self.Y), preds)

    # เดิม: rand(c)
    def rand(self, c):
        return np.random.rand() * c

    # เดิม: update_velo(...)
    def update_velo(self, v, pbest, gbest, w):
        return (self.inertia * v) + \
               (self.rand(self.c1) * (pbest - w)) + \
               (self.rand(self.c2) * (gbest - w))

    # ---------- helpers ใหม่ (ภายใน) ----------
    @staticmethod
    def _clone_params(pack):
        """สำเนาพารามิเตอร์ (deep enough) เป็น object-array รูปแบบเดิม"""
        L = pack.shape[0]
        out = np.empty((L, 2), dtype=object)
        for i in range(L):
            Wi, bi = pack[i, 0], pack[i, 1]
            out[i, 0] = Wi.copy()
            out[i, 1] = bi.copy()
        return out

    # ---------- main training loop (ข้อความ log คงเดิม) ----------
    def train(self):
        velocity = {}   # scalar ต่ออนุภาค
        weights  = {}   # object-array params ต่ออนุภาค
        pbest    = np.zeros(self.particles, dtype=float)

        # Initialize swarm
        for i in range(self.particles):
            velocity[i] = np.random.uniform(-0.1, 0.1)                  # scalar
            weights[i]  = self._clone_params(self.mlp._init_weights())  # params ใหม่
            pbest[i]    = self._objective(weights[i])

        w_pbest = {i: self._clone_params(weights[i]) for i in range(self.particles)}
        g_idx   = int(np.argmin(pbest))
        gbest   = float(pbest[g_idx])
        w_gbest = self._clone_params(w_pbest[g_idx])
        iteration = 0

        while iteration <= self.max_iter:
            for i in range(self.particles):
                score = self._objective(weights[i])

                if score < pbest[i]:
                    pbest[i]   = score
                    w_pbest[i] = self._clone_params(weights[i])

                if score < gbest:
                    gbest   = float(score)
                    w_gbest = self._clone_params(weights[i])

                # velocity (scalar) + broadcasting กับ object-array
                velocity[i] = self.update_velo(velocity[i], w_pbest[i], w_gbest, weights[i])
                weights[i]  = weights[i] + velocity[i]

            if iteration > 0:
                # รูปแบบ log เหมือนเดิมทุกอักษร
                print(f"[Day={self.ndays} | Fold={self.fold+1}] Iteration {iteration}/{self.max_iter} | Best = {gbest:.6f}")
            self.best_iters.append(iteration)
            self.best_values.append(gbest)
            iteration += 1

        self.mlp.parameters = self._clone_params(w_gbest)

    def evaluate(self, Xtest, Ytest):
        preds  = [self.mlp.forwardpropa(x) for x in np.asarray(Xtest, dtype=float)]
        y_norm = normalize(Ytest, Ytest)
        return MAE(y_norm, preds)


# ============================== Main Runner ===============================
if __name__ == "__main__":
    print("========================================================")
    print("Train MLP using PSO for Benzene Concentration Prediction")
    print("========================================================")

    file = "AirQualityUCI.xlsx"
    k = 10

    data = load_excel_data(file)
    data_5day  = create_new_data(data, 5)
    data_10day = create_new_data(data, 10)

    size_lay      = [8, 16, 1]
    particle      = 10
    c_cognitive   = 1.5
    c_social      = 1.5
    inertia       = 0.7
    max_iteration = 50

    mae_5_list, mae_10_list = [], []

    for f in range(k):
        print("--------------------------------------------------------")
        print(f"Fold {f+1}/{k}")

        # 5-day prediction
        Xtrain5, Ytrain5, Xtest5, Ytest5 = k_fold_s(data_5day, f, k)
        mlp5 = MLP(size_lay)
        pso5 = PSO(mlp5, Xtrain5, Ytrain5, particle, c_cognitive, c_cognitive, inertia, max_iteration, 5, f)
        pso5.train()
        mae_5 = pso5.evaluate(Xtest5, Ytest5)
        mae_5_list.append(mae_5)
        print(f"[5-day ] MAE = {mae_5:.6f}")

        # 10-day prediction
        Xtrain10, Ytrain10, Xtest10, Ytest10 = k_fold_s(data_10day, f, k)
        mlp10 = MLP(size_lay)
        pso10 = PSO(mlp10, Xtrain10, Ytrain10, particle, c_cognitive, c_cognitive, inertia, max_iteration, 10, f)
        pso10.train()
        mae_10 = pso10.evaluate(Xtest10, Ytest10)
        mae_10_list.append(mae_10)
        print(f"[10-day] MAE = {mae_10:.6f}")

    print("--------------------------------------------------------")
    print("Summary Results")
    print(f"5-day  MAE by fold:  {', '.join(f'{m:.6f}' for m in mae_5_list)}")
    print(f"5-day  Average MAE :  {np.mean(mae_5_list):.6f}")
    print(f"10-day MAE by fold:  {', '.join(f'{m:.6f}' for m in mae_10_list)}")
    print(f"10-day Average MAE :  {np.mean(mae_10_list):.6f}")
