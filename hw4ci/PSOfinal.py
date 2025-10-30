import pandas as pd
import numpy as np

# ====================== Load Excel ======================
def load_excel_data(file_path):
    """
    Load AirQualityUCI.xlsx and select specific attributes.
    Input:  file_path = path to Excel file
    Output: numpy array of selected columns
    """
    # อ่านไฟล์ Excel ด้วย pandas (ใช้ engine="openpyxl")
    data = pd.read_excel(file_path, engine="openpyxl")
    # แปลงเป็น numpy array เพื่อเข้าถึงเร็วขึ้น
    arr = data.to_numpy()
    # Select attributes 3,6,8,10,11,12,13,14 for inputs and 5 for output
    attributes = [3, 6, 8, 10, 11, 12, 13, 14, 5]
    new_data = []
    # วนทุกแถว ดึงเฉพาะคอลัมน์ที่สนใจ
    for i in range(len(data)):
        row = [arr[i][col] for col in attributes]
        new_data.append(row)
    return np.array(new_data)


# ========================= MLP =========================
class MLP:
    """
    โครงข่ายประสาทเทียมแบบง่าย (Multi-Layer Perceptron)
    - size_lay: เช่น [8, 16, 1] หมายถึง 8 อินพุต -> ซ่อนไว้ 16 -> เอาต์พุต 1
    - ใช้ Sigmoid ทุกชั้น (รวมถึงเอาต์พุต)
    """
    def __init__(self, size_lay):
        self.size_lay = size_lay
        # สุ่มน้ำหนักและไบแอสเริ่มต้นสำหรับทุกชั้น
        self.parameters = self._init_weights()


    def _init_weights(self):
        """Initialize weight and bias for each layer"""
        # params มีรูป (จำนวนชั้นเชื่อมต่อ, 2) => [W, b] ต่อชั้น
        params = np.empty((len(self.size_lay) - 1, 2), dtype=object)
        for i in range(len(self.size_lay) - 1):
            # สุ่มน้ำหนัก W ขนาด [n_in, n_out]
            W = np.random.randn(self.size_lay[i], self.size_lay[i + 1])
            b = np.zeros((1, self.size_lay[i + 1]))
            params[i, 0] = W
            params[i, 1] = b
        return params
    
    def sigmoid(self, x):
        ## ฟังก์ชันกระตุ้น Sigmoid 1/(1+e^-x)
        return 1 / (1 + np.exp(-x))

    def forwardpropa(self, X):
        """
        ทำ forwardpropa pass ทีละตัวอย่าง (X คือเวกเตอร์ฟีเจอร์ 1 แถว)
        - ไล่คูณ W และบวก b ทีละชั้น แล้วผ่าน sigmoid
        - คืนค่าเป็นสเกลาร์ช่องแรกของเอาต์พุตชั้นสุดท้าย (A[0][0])
        หมายเหตุ: โค้ดนี้ออกแบบมาใช้พยากรณ์ทีละ 1 แถว หากต้องการแบบแบทช์ต้องปรับเพิ่ม
        """
        A = X
        for i in range(len(self.parameters)):
            W, b = self.parameters[i]
            Z = np.dot(A, W) + b
            A = self.sigmoid(Z)
        return A[0][0]


# ========================= PSO =========================
class PSO:
    def __init__(self, mlp, X, Y, particles, c1, c2, inertia, max_iter, ndays, fold):
        # เก็บอ้างอิงโมเดล
        self.mlp = mlp

        # แปลง X, Y ให้เป็น numpy array ชัดเจน (ไม่เปลี่ยนค่า)
        self.X = np.asarray(X)
        self.Y = np.asarray(Y).reshape(-1)  # ทำให้เป็นเวกเตอร์ 1D เฉย ๆ

        # ค่าพารามิเตอร์ของฝูง
        self.particles = int(particles)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.inertia = float(inertia)
        self.max_iter = int(max_iter)

        # สำหรับ log/แสดงผลตามที่ใช้เดิม
        self.ndays = ndays
        self.fold = fold

        # เก็บประวัติผลลัพธ์ (เหมือนเดิม)
        self.best_values = []
        self.best_iters = []

        # ตรวจสอบค่าสัมประสิทธิ์ (เหมือนเดิม)
        self._check_coefficients()

    def rand(self, c):
        return np.random.rand() * c
    
    def _check_coefficients(self):
        # ถ้า c1+c2 > 4 ให้หยุดเพราะอาจทำให้ระบบไม่เสถียร
        if self.c1 + self.c2 > 4:
            raise ValueError("Sum of c1 and c2 must not exceed 4")

    def _objective(self, params):
        # ฟังก์ชันเป้าหมาย: ควบคุมให้ MAE ต่ำสุด
        # นำชุดพารามิเตอร์ (W,b) มาใส่ในโมเดลแล้วคำนวณ MAE บน data train
        self.mlp.parameters = params
        predictions = [self.mlp.forwardpropa(x) for x in self.X]
        return MAE(normalize(self.Y, self.Y), predictions)
        # คำนวณ MAE บนสเกล normalized (normalize ด้วยข้อมูลจริงของชุดนี้เอง)


    def update_velo(self, v, pbest, gbest, w):
        # อัปเดต "ความเร็ว" ของพารามิเตอร์ตามสูตร PSO แบบง่าย
        return (self.inertia * v) + \
               (self.rand(self.c1) * (pbest - w)) + \
               (self.rand(self.c2) * (gbest - w))

    def train(self):
        # โครงสร้างเก็บ velocity และ weights ของแต่ละอนุภาค
        velocity = {}
        weights = {}
        pbest = np.zeros(self.particles)

        # Initialize swarm
        for i in range(self.particles):
            velocity[i] = np.random.uniform(-0.1, 0.1)
            weights[i] = self.mlp._init_weights()
            pbest[i] = self._objective(weights[i])
        # เก็บสำเนาน้ำหนักที่ทำ pbest ได้ (personal best positions)
        w_pbest = weights.copy()
        gbest = pbest[np.argmin(pbest)]
        w_gbest = w_pbest[np.argmin(pbest)]
        iteration = 0

        # main loop
        while iteration <= self.max_iter:
            for i in range(self.particles):
                score = self._objective(weights[i])
                if score < pbest[i]:
                    pbest[i] = score
                    w_pbest[i] = weights[i]
                if score < gbest:
                    gbest = score
                    w_gbest = weights[i]
                velocity[i] = self.update_velo(velocity[i], w_pbest[i], w_gbest, weights[i])
                weights[i] = weights[i] + velocity[i]

            if iteration > 0:
                print(f"[Day={self.ndays} | Fold={self.fold+1}] Iteration {iteration}/{self.max_iter} | Best = {gbest:.6f}")
            self.best_iters.append(iteration)
            self.best_values.append(gbest)
            iteration += 1

        self.mlp.parameters = w_gbest

    def evaluate(self, Xtest, Ytest):
        # ประเมินโมเดลบนชุดทดสอบ (พยากรณ์ทีละตัวอย่าง)
        predictions = [self.mlp.forwardpropa(x) for x in Xtest]
        Y_norm = normalize(Ytest, Ytest)
        error = MAE(Y_norm, predictions)
        return error


# ========================= Utility Functions =========================
def k_fold_s(data, fold, k):
    # สุ่มสับข้อมูลก่อน split (shuffling in-place)
    np.random.shuffle(data)
    X = data[:, :-1]
    Y = data[:, -1]
    X_sets = np.array_split(X, k)
    Y_sets = np.array_split(Y, k)
    X_test, Y_test = X_sets[fold], Y_sets[fold]
    X_train = np.concatenate([X_sets[i] for i in range(k) if i != fold])
    Y_train = np.concatenate([Y_sets[i] for i in range(k) if i != fold])
    return X_train, Y_train, X_test, Y_test


def MAE(true_Y, pred_Y):
    # Mean Absolute Error: ค่าเฉลี่ยของ |y_true - y_pred|
    true_Y = np.array(true_Y)
    pred_Y = np.array(pred_Y)
    return np.mean(np.abs(true_Y - pred_Y))


def normalize(data, value):
    """Normalize values to range [0,1]"""
    min_val = np.min(data)
    max_val = np.max(data)
    return (value - min_val) / (max_val - min_val)


def denormalize(data, value):
    """Convert normalized values back to original scale"""
    min_val = np.min(data)
    max_val = np.max(data)
    return value * (max_val - min_val) + min_val


def create_new_data(data, look_ahead):
    """
    Create new dataset for multi-day prediction.
    Shift target value by 24 * look_ahead (hourly data).
    """
    X = data[:, :-1]
    Y = data[:, -1]
    shifted_Y = np.roll(Y, -24 * look_ahead)
    new_data = np.concatenate((X, shifted_Y.reshape(-1, 1)), axis=1)
    return new_data[:-24 * look_ahead]


# ========================= Main =========================
if __name__ == "__main__":
    print("========================================================")
    print("Train MLP using PSO for Benzene Concentration Prediction")
    print("========================================================")

    file = "AirQualityUCI.xlsx"
    k = 10

    data = load_excel_data(file)
    data_5day = create_new_data(data, 5)
    data_10day = create_new_data(data, 10)

    size_lay = [8, 16, 1]
    particle = 10 # จำนวนอนุภาค
    c_cognitive = 1.5 # c1 (ส่วนตัวเอง)
    c_social = 1.5 # c2 (ส่วนสังคม)  <-- (หมายเหตุ: โค้ดตอนเรียกใช้ด้านล่างใส่ c_cognitive ซ้ำ)
    inertia = 0.7 # ค่าน้ำหนักความเร็วเดิม
    max_iteration = 50 # จำนวนรอบอัปเดต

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
