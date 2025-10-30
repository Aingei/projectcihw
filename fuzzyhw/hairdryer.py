import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# -------------------------------
# 1. กำหนดตัวแปร Input และ Output
# -------------------------------

# ความเปียกของผม (0 = แห้งสนิท, 10 = เปียกมาก)
wet = ctrl.Antecedent(np.arange(0, 10.1, 0.1), 'wetness')

# อุณหภูมิรอบห้อง (10–40 °C)
temp = ctrl.Antecedent(np.arange(10, 40.1, 0.1), 'ambient')

# กำลังไดร์ (0–100 %)
power = ctrl.Consequent(np.arange(0, 100.1, 0.1), 'power')

# -------------------------------
# 2. กำหนด Membership Functions
# -------------------------------

# ความเปียกของผม
wet['low']    = fuzz.trimf(wet.universe, [0, 0, 4])     # เปียกน้อย
wet['medium'] = fuzz.trimf(wet.universe, [2, 5, 8])     # ปานกลาง
wet['high']   = fuzz.trimf(wet.universe, [6, 10, 10])   # เปียกมาก

# อุณหภูมิรอบห้อง
temp['cold']        = fuzz.trimf(temp.universe, [10, 10, 20])   # หนาว
temp['comfortable'] = fuzz.trimf(temp.universe, [18, 25, 30])   # สบาย
temp['hot']         = fuzz.trimf(temp.universe, [28, 40, 40])   # ร้อน

# กำลังไดร์
power['low']    = fuzz.trimf(power.universe, [0, 0, 40])       # กำลังต่ำ
power['medium'] = fuzz.trimf(power.universe, [30, 50, 70])     # กำลังกลาง
power['high']   = fuzz.trimf(power.universe, [60, 100, 100])   # กำลังสูง

# -------------------------------
# 3. กำหนด Rules
# -------------------------------
rules = []

# ถ้าผมเปียกมาก → ส่วนใหญ่ใช้กำลังสูง
rules.append(ctrl.Rule(wet['high'] & temp['cold'],        power['high']))
rules.append(ctrl.Rule(wet['high'] & temp['comfortable'], power['high']))
rules.append(ctrl.Rule(wet['high'] & temp['hot'],         power['medium']))

# ถ้าผมเปียกปานกลาง → ปรับตามอุณหภูมิ
rules.append(ctrl.Rule(wet['medium'] & temp['cold'],        power['medium']))
rules.append(ctrl.Rule(wet['medium'] & temp['comfortable'], power['medium']))
rules.append(ctrl.Rule(wet['medium'] & temp['hot'],         power['low']))

# ถ้าผมแห้ง → ใช้กำลังต่ำเสมอ
rules.append(ctrl.Rule(wet['low'] & temp['cold'],        power['low']))
rules.append(ctrl.Rule(wet['low'] & temp['comfortable'], power['low']))
rules.append(ctrl.Rule(wet['low'] & temp['hot'],         power['low']))

# -------------------------------
# 4. สร้างระบบควบคุมและตัวจำลอง
# -------------------------------
sys = ctrl.ControlSystem(rules)               # รวม rules เข้าเป็นระบบ fuzzy
sim = ctrl.ControlSystemSimulation(sys)       # ตัวจำลอง fuzzy inference

# -------------------------------
# 5. รันทดสอบกับค่า input
# -------------------------------
examples = [
    (9.0, 12.0),   # ผมเปียกมาก + ห้องหนาว → น่าจะใช้กำลังสูง
    (9.0, 33.0),   # ผมเปียกมาก + ห้องร้อน → ลดลงมาเป็นกลาง
    (3.0, 15.0),   # เปียกเล็กน้อย + หนาว → กำลังต่ำ
    (1.0, 30.0),   # เกือบแห้ง + ห้องร้อน → ต่ำมาก
    (5.0, 25.0),   # เปียกกลาง + อากาศสบาย → กำลังกลาง
]

print("Wetness | Temp | Power Output (%)")
print("-----------------------------------")
for w, t in examples:
    sim.input['wetness'] = w
    sim.input['ambient'] = t
    sim.compute()  # รัน fuzzy inference
    print(f"{w:7.2f} | {t:5.2f} | {sim.output['power']:14.2f}")

# -------------------------------
# 6. Visualization: Heatmap
# -------------------------------
W_vals = np.linspace(0, 10, 41)
T_vals = np.linspace(10, 40, 31)
Power_grid = np.zeros((len(T_vals), len(W_vals)))

# คำนวณผลลัพธ์ทั้งหมดบน grid (wetness × temp)
for i, T in enumerate(T_vals):
    for j, W in enumerate(W_vals):
        sim.input['wetness'] = W
        sim.input['ambient'] = T
        sim.compute()
        Power_grid[i, j] = sim.output['power']

# วาดแผนที่สี
plt.figure(figsize=(8, 6))
plt.contourf(W_vals, T_vals, Power_grid, levels=30, cmap='jet')
plt.colorbar(label="Hairdryer Power (%)")
plt.xlabel("Wetness of Hair (0 = dry, 10 = very wet)")
plt.ylabel("Ambient Temperature (°C)")
plt.title("Fuzzy Control Surface for Hairdryer")
plt.show()
