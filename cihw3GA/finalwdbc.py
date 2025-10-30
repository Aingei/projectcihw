import numpy as np
import random
import csv
import time

# ============================== Data ==============================
def read_wdbc():
    # อ่านไฟล์ WDBC สองชื่อที่เป็นไปได้ ('wdbc.data.txt' หรือ 'wdbc.data') แล้วคืนค่า X (ฟีเจอร์ 30 ตัว) และ y (ฉลาก: M=1, B=0) เป็น numpy array
    # ป้องกัน: ถ้าไม่พบไฟล์ทั้งสองชื่อ ให้ raise FileNotFoundError เพื่อแจ้งผู้ใช้
    for fn in ("wdbc.data.txt","wdbc.data"):  # เผื่อชื่อไฟล์ 2 แบบ
        try:
            X, y = [], []
            with open(fn, "r", newline="") as f:
                rdr = csv.reader(f)
                for row in rdr:
                    if len(row) >= 32:
                        # label 'M' = 1, 'B' = 0
                        y.append(1 if row[1].strip() == "M" else 0)
                        # แปลงเป็น float
                        X.append([float(v) for v in row[2:32]])
            X = np.asarray(X, dtype=float)
            y = np.asarray(y, dtype=int)
            if X.size > 0:
                print(f"Loaded '{fn}' ({X.shape[0]} samples, {X.shape[1]} features)")
                return X, y
        except FileNotFoundError:
            # ถ้าไม่พบไฟล์ชื่อนี้ ให้ลองชื่อถัดไปในลูป
            pass
    # ถ้าออกจากลูปแล้วยังไม่ return แสดงว่าไม่พบไฟล์ทั้งสองชื่อ
    raise FileNotFoundError("ไม่พบ wdbc.data.txt or ไม่พบ wdbc.data")
            
def zscore_fit(X):
    # คำนวณสถิติสำหรับ Z-score normalization จากชุดฝึก: ค่าเฉลี่ย (mu) และส่วนเบี่ยงเบนมาตรฐาน (sd)
    # เคส sd=0 แทนด้วย 1 เพื่อเลี่ยงหาร 0
    # ทำแยกต่อ fold เพื่อป้องกัน data leakage
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0.0] = 1.0
    return mu, sd

def zscore_apply(X, mu, sd):
    # ปรับสเกลข้อมูลด้วย Z-score: (X - mu) / sd
    return (X - mu) / sd

# ============================== Model (MLP) ==============================
class MLP:
    # โมเดล Multilayer Perceptron แบบกำหนดชั้นซ่อนไว้ในลิสต์ hidden
    # self.shape [n_in] + hidden + [n_out]
    # self.W, self.b รายการของเมทริกซ์น้ำหนักและเวกเตอร์ไบแอสของแต่ละชั้น
    # ใช้ sigmoid เป็น activation ทุกชั้น (รวมเอาต์พุต) เพื่อทำ binary classification
    # มีเมทอดแปลงพารามิเตอร์เป็นเวกเตอร์/จากเวกเตอร์ เพื่อใช้กับ GA
    def __init__(self, n_in, hidden, n_out=1):
        self.shape = [n_in] + list(hidden) + [n_out]
        self.W = []
        self.b = []
        self._rand_init()

    def _rand_init(self):
        # สุ่มเริ่มต้นน้ำหนัก/ไบแอส
        # น้ำหนักใช้สเกลแบบ Xavier-like: std = sqrt(2/(fan_in+fan_out)) ช่วยให้การกระจายค่าเอาต์พุตสมเหตุสมผลในช่วงเริ่มต้น (ไม่อิ่มตัวเร็ว)
        # ไบแอสเริ่มแบบ uniform ช่วงเล็ก ๆ
        self.W.clear(); self.b.clear()
        for i in range(len(self.shape) - 1):
            fan_in, fan_out = self.shape[i], self.shape[i + 1]
            std = np.sqrt(2.0 / (fan_in + fan_out))  # Xavier-like
            self.W.append(np.random.randn(fan_in, fan_out) * std)
            self.b.append(np.random.uniform(-0.1, 0.1, size=(fan_out,)))

    @staticmethod
    def _sigmoid(x):
        # Sigmoid แบบครอปค่าอินพุตเพื่อเลี่ยง overflow ของ exp()
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, X):
        # ทำ forward pass ผ่านทุกชั้น a = sigmoid(a @ W + b)
        a = X
        for W, b in zip(self.W, self.b):
            a = self._sigmoid(a @ W + b)
        return a

    def predict(self, X):
        # ทำนายเป็นคลาส 0/1 ด้วย threshold 0.5 จากค่าเอาต์พุต sigmoid
        return (self.forward(X).ravel() > 0.5).astype(int)

    def to_vector(self):
        # แปลงพารามิเตอร์ (b และ W ของทุกชั้น) ต่อรวมเป็นเวกเตอร์เดียว
        # เหตุผล GA ใช้ง่ายกับโครโมโซมแบบเวกเตอร์หนึ่งมิติ
        parts = []
        for W, b in zip(self.W, self.b):
            parts.append(b.ravel())
            parts.append(W.ravel())
        return np.concatenate(parts)

    def from_vector(self, vec):
        # เขียนค่าจากเวกเตอร์กลับไปยังโครงสร้าง (b, W) ของแต่ละชั้น
        pos = 0
        for i in range(len(self.W)):
            out_dim = self.b[i].shape[0]
            self.b[i] = vec[pos:pos + out_dim]
            pos += out_dim
            r, c = self.W[i].shape
            sz = r * c
            self.W[i] = vec[pos:pos + sz].reshape(r, c)
            pos += sz

# ============================== GA ==============================
class GeneticAlgorithm:
    # อัลกอริทึมพันธุกรรมสำหรับค้นหาน้ำหนักของ MLP
    # pop ขนาดประชากร (กี่โมเดล/รุ่น) , mut_rate ความน่าจะเป็นที่ยีนแต่ละตำแหน่งจะกลายพันธุ์ , cx_rate โอกาสทำ crossover (สองจุด)
    # sigma ส่วนเบี่ยงเบนมาตรฐานของ Gaussian noise ที่ใช้ตอน mutation , eps ค่าเล็ก ๆ กันหารศูนย์เวลาคิดสัดส่วนความน่าจะเป็นตอน roulette-wheel
    def __init__(self, pop=60, mut_rate=0.10, cx_rate=0.80, sigma=0.5, eps=1e-6):
        self.pop = pop
        self.mut_rate = mut_rate
        self.cx_rate = cx_rate
        self.sigma = sigma
        self.eps = eps

    @staticmethod
    def _fitness(model, X, y):
        # fitness = Accuracy บนชุดฝึก (ภายในรุ่นนั้น)
        pred = model.predict(X)
        return float((pred == y).mean())

    def _spawn(self, tmpl: MLP):
        # สร้างประชากรเริ่มต้นตามhidden tmpl (แต่ค่าน้ำหนักสุ่มใหม่)
        return [MLP(tmpl.shape[0], tmpl.shape[1:-1], tmpl.shape[-1]) for _ in range(self.pop)]

    def _select_pair(self, pool, fit):
        ranks = np.argsort(np.argsort(fit)) + 1
        probs = ranks / ranks.sum()
        i = np.random.choice(len(pool), p=probs)
        # เลี่ยงสุ่มได้ตัวเดิมซ้ำตรง ๆ
        j = i
        while j == i:
            j = np.random.choice(len(pool), p=probs)
        return pool[i], pool[j]

    def _crossover(self, a: MLP, b: MLP):
        # two-point crossover ระหว่างโครโมโซมของพ่อแม่ a, b
        # ถ้าไม่ผ่านเกณฑ์ cx_rate จะกลับเป็นเหมือนเดิม (ไม่ crossover)
        # ป้องกันเคสเวกเตอร์สั้นเกินจนเลือกช่วงไม่ได้ (L < 3)
        if random.random() > self.cx_rate:
            c1 = MLP(a.shape[0], a.shape[1:-1], a.shape[-1]); c1.from_vector(a.to_vector())
            c2 = MLP(b.shape[0], b.shape[1:-1], b.shape[-1]); c2.from_vector(b.to_vector())
            return c1, c2
        va, vb = a.to_vector(), b.to_vector()
        L = min(len(va), len(vb))
        if L < 3:
            # เวคเตอร์สั้นเกิน: ไม่ crossover
            c1 = MLP(a.shape[0], a.shape[1:-1], a.shape[-1]); c1.from_vector(a.to_vector())
            c2 = MLP(b.shape[0], b.shape[1:-1], b.shape[-1]); c2.from_vector(b.to_vector())
            return c1, c2
        # สุ่มตำแหน่งตัดสองจุด p1 < p2 แล้วสลับช่วงกลาง
        p1 = random.randint(1, L - 2)
        p2 = random.randint(p1 + 1, L - 1)  # บังคับ p2 > p1
        va[p1:p2], vb[p1:p2] = vb[p1:p2].copy(), va[p1:p2].copy()
        c1 = MLP(a.shape[0], a.shape[1:-1], a.shape[-1]); c1.from_vector(va)
        c2 = MLP(b.shape[0], b.shape[1:-1], b.shape[-1]); c2.from_vector(vb)
        return c1, c2

    def _mutate(self, m: MLP):
        # กลายพันธุ์โดยสุ่มตำแหน่งตาม mut_rate แล้วบวก Gaussian noise (sigma)
        # เพิ่มความหลากหลาย (exploration) ลดโอกาสติด local minimum
        v = m.to_vector()
        mask = np.random.rand(v.size) < self.mut_rate
        if mask.any():
            v[mask] += np.random.normal(0.0, self.sigma, size=mask.sum())
        m.from_vector(v)
        return m

    def evolve(self, X, y, tmpl: MLP, generations=200, log_every=50):
        # GA ประเมิน fitness ของประชากร , เก็บ elite (ตัวที่ดีที่สุด) ไว้ตรง ๆ , เติมประชากรรุ่นใหม่ด้วยการเลือกพ่อแม่ → crossover → mutate , ทำซ้ำจนถึงจำนวนรุ่นที่กำหนด
        # log_every: พิมพ์ Best fitness ทุก ๆ N รุ่น คืนค่าโมเดลที่ดีที่สุดและลิสต์ fitness ของรุ่นสุดท้าย
        pop = self._spawn(tmpl)
        for g in range(generations):
            fits = [self._fitness(ind, X, y) for ind in pop]
            best_id = int(np.argmax(fits))
            best_fit = fits[best_id]
            if g % log_every == 0:
                print(f"Gen {g:4d} | Best fitness = {best_fit:.4f}")

            # clone elite (ไม่ให้ reference เดิมเผลอโดนแก้)
            elite = MLP(tmpl.shape[0], tmpl.shape[1:-1], tmpl.shape[-1])
            elite.from_vector(pop[best_id].to_vector())
            
            # สร้างรุ่นใหม่: [elite] + (ลูกจากการคัดเลือก/ผสม/กลายพันธุ์) จนครบขนาดประชากร
            new_pop = [elite]
            while len(new_pop) < self.pop:
                p1, p2 = self._select_pair(pop, fits)
                c1, c2 = self._crossover(p1, p2)
                new_pop.append(self._mutate(c1))
                if len(new_pop) < self.pop:
                    new_pop.append(self._mutate(c2))
            pop = new_pop
        # หลังจบรุ่นสุดท้าย เลือกตัวที่ fitness สูงสุดเป็นผลลัพธ์
        fits = [self._fitness(ind, X, y) for ind in pop]
        return pop[int(np.argmax(fits))], fits

# ============================== Metrics & CV ==============================
def binary_metrics(y_true, y_pred):
    
    # คำนวณตัวชี้วัดสำหรับ binary classification
    # Confusion matrix TP, FP, FN, TN
    # Accuracy, Precision, Recall, F1
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "cm": (tp, fp, fn, tn)}

def k_fold_split( y, k=10):
    # แบ่งดัชนีข้อมูลเป็น k folds แบบ stratified (คงสัดส่วนคลาสในแต่ละ fold)
    # ใช้ RNG คงที่ (seed=42) เพื่อให้ reproducible
    # คืนลิสต์ [(train_idx, test_idx), ...] ยาว k ชุด
    n_samples = len(y)
    rng = np.random.default_rng(42)
    y = np.asarray(y)
    folds = []
    cls_vals = np.unique(y)
    # รวบรวม index ของแต่ละคลาส แล้วสับ (shuffle) แยกกัน
    cls_indices = {c: np.where(y == c)[0] for c in cls_vals}
    for c in cls_vals: rng.shuffle(cls_indices[c])
    # ตัดแบ่ง index ของแต่ละคลาสออกเป็น k ส่วน
    cls_splits = {c: np.array_split(cls_indices[c], k) for c in cls_vals}
    all_idx = np.arange(n_samples)
    for i in range(k):
        # test fold นี้ = รวมส่วนที่ i ของทุกคลาส -> คงสัดส่วน
        test_idx = np.concatenate([cls_splits[c][i] for c in cls_vals])
        train_mask = np.ones(n_samples, dtype=bool); train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        folds.append((train_idx, test_idx))
    return folds

def cross_validation(X, y, hidden, population_size=50, mutation_rate=0.1, crossover_rate=0.8,
                     generations=100, k=10, print_interval=100):
    
    # รัน Stratified K-Fold cross-validation สำหรับ hidden ที่กำหนดขั้นตอนต่อ fold
    # แยก train/test ตาม index fit Z-score บน train แล้ว apply train/test 
    # สร้าง MLP ตาม hidden + รัน GA เพื่อ evolve น้ำหนัก generations รุ่น
    # ประเมินบน test แล้วเก็บ Acc/P/R/F1
    # คืนผลสรุป (ค่าเฉลี่ย ± ส่วนเบี่ยงเบนมาตรฐาน) สำหรับ Accuracy และค่าเฉลี่ยของ Precision/Recall/F1
    
    folds = k_fold_split( y, k)
    accs, precs, recs, f1s = [], [], [], []

    print(f"\n{'='*60}")
    print(f"Testing architecture: Input({X.shape[1]}) -> {hidden} -> Output(1)")
    print(f"{'='*60}")

    t0 = time.time()
    for fold_num, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_num + 1}/{k} ---")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Normalize ต่อ fold (กัน leakage)
        mu, sd = zscore_fit(X_train)
        X_train = zscore_apply(X_train, mu, sd)
        X_test  = zscore_apply(X_test,  mu, sd)
        
        # GA สุ่มเริ่มน้ำหนักเองตอน spawn
        mlp_tmpl = MLP(n_in=X.shape[1], hidden=hidden, n_out=1)
        # ตั้งค่า GA ตามพารามิเตอร์ที่ส่งเข้ามา
        ga = GeneticAlgorithm(pop=population_size, mut_rate=mutation_rate, cx_rate=crossover_rate)
        best_mlp, _ = ga.evolve(X_train, y_train, tmpl=mlp_tmpl, generations=generations, log_every=print_interval)

        # ประเมินโมเดลที่ดีที่สุดบนชุดทดสอบของ fold นี้
        preds = best_mlp.predict(X_test)
        m = binary_metrics(y_test, preds)
        accs.append(m["acc"]); precs.append(m["prec"]); recs.append(m["rec"]); f1s.append(m["f1"])
        print(f"Test Acc={m['acc']:.4f} | P={m['prec']:.4f} R={m['rec']:.4f} F1={m['f1']:.4f} | CM(TP,FP,FN,TN)={m['cm']}")
    # สรุปผลหลังครบทุก fold
    elapsed = time.time() - t0
    mean_acc, std_acc = np.mean(accs), np.std(accs)
    mean_prec, mean_rec, mean_f1 = np.mean(precs), np.mean(recs), np.mean(f1s)

    print(f"\n{'='*60}")
    print(f"Results for {hidden}:")
    print(f"Accuracy : {mean_acc:.4f} (+/- {std_acc:.4f})")
    print(f"Precision: {mean_prec:.4f} | Recall: {mean_rec:.4f} | F1: {mean_f1:.4f}")
    print(f"Time: {elapsed:.1f} s")
    print(f"{'='*60}\n")

    return (mean_acc, std_acc), (mean_prec, mean_rec, mean_f1)

# ============================== Runner ==============================
def main():
    # ตั้งค่า ตั้ง seed ให้ทำซ้ำได้ โหลดข้อมูล WDBC กำหนด hidden ที่ต้องทดสอบ + พารามิเตอร์ GA/CV รัน cross_validation() 
    
    # reproducibility
    random.seed(1234)
    np.random.seed(1234)

    print("Train Multilayer Perceptron with Genetic Algorithms (WDBC)")
    print("Cross-validation: 10-fold (Stratified)")
    print("="*60)

    X, y = read_wdbc()
    print(f"Class distribution: M={int(y.sum())}, B={int(len(y) - y.sum())}")

    # สถาปัตยกรรมที่ทดสอบ
    arch_list = [[10], [30], [12, 5], [10, 15]]
    # พารามิเตอร์ GA/CV
    POP, MUT, CXR, GENS, LOG, KFOLD = 100, 0.10, 0.80, 200, 50, 10

    summary = []
    for arch in arch_list:
        #  รัน 10-fold CV สำหรับสถาปัตยกรรม arch พร้อม GA params ด้านบน
        (mean_acc, std_acc), (mean_prec, mean_rec, mean_f1) = cross_validation(
            X, y, hidden=arch,
            population_size=POP, mutation_rate=MUT, crossover_rate=CXR,
            generations=GENS, k=KFOLD, print_interval=LOG)
        print(f"Summary for {arch}: Acc={mean_acc:.4f} (+/- {std_acc:.4f}) | "
              f"P={mean_prec:.4f} R={mean_rec:.4f} F1={mean_f1:.4f}")
        summary.append((arch, mean_acc, std_acc, mean_prec, mean_rec, mean_f1))

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    # หาตัวที่ให้ Accuracy เฉลี่ยสูงสุด
    best = max(summary, key=lambda t: t[1])
    for arch, m_acc, s_acc, mp, mr, mf1 in summary:
        print(f"Arch {arch}: Acc={m_acc:.4f} (+/- {s_acc:.4f}) | P={mp:.4f} R={mr:.4f} F1={mf1:.4f}")
    print(f"\nBest : {best[0]}  =>  Acc={best[1]:.4f} (+/- {best[2]:.4f}), "
          f"P={best[3]:.4f} R={best[4]:.4f} F1={best[5]:.4f}")

if __name__ == "__main__":
    main()
