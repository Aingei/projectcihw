import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt

# -------------------------------
# 1. Universe
# -------------------------------
x_wet  = np.linspace(0, 10, 1001)     # ความเปียก (0-10)
x_temp = np.linspace(10, 40, 1001)    # อุณหภูมิห้อง (10-40)
x_pow  = np.linspace(0, 100, 1001)    # กำลังไดร์ (0-100)

# -------------------------------
# 2. Membership Functions
# -------------------------------

wet_lo = fuzz.trapmf(x_wet, [0, 0, 1, 4])   # แห้ง/เปียกน้อย
wet_md = fuzz.trimf(x_wet,  [3, 5, 7])      # เปียกปานกลาง
wet_hi = fuzz.trapmf(x_wet, [7.5, 8.5, 10, 10])   # เปียกมาก (ที่ wet=10 ยังมีค่า µ=1)

# อุณหภูมิ: ใช้สามเหลี่ยมทั้งหมด เพื่อลดโอกาสยิงเต็ม 1 กว้าง ๆ
temp_cold = fuzz.trimf(x_temp, [10, 14, 20])    # หนาว
temp_comf = fuzz.trimf(x_temp, [18, 25, 30])    # สบาย  
temp_hot  = fuzz.trimf(x_temp, [30, 36, 40])    # ร้อน

# กำลังไดร์: ทำ High เป็นสามเหลี่ยม (กันค่า centroid ล็อก)
pow_vl = fuzz.trimf(x_pow, [0, 5, 20])      # Very Low
pow_lo = fuzz.trimf(x_pow, [15, 30, 45])    # Low
pow_ml = fuzz.trimf(x_pow, [40, 50, 60])    # Medium Low
pow_mh = fuzz.trimf(x_pow, [55, 70, 85])    # Medium High
pow_hi = fuzz.trimf(x_pow, [80, 90, 100])   # High

# -------------------------------
# 3. Fuzzification (input)
# -------------------------------
wet_input = float(input("wet (0-10): ")) # รับค่าความเปียกจากผู้ใช้
temp_input = float(input("temp (10-40): ")) # รับค่าอุณหภูมิห้อง

# คำนวณ degree ของ input ว่าอยู่ในแต่ละ MF มากน้อยแค่ไหน
wet_level_lo = fuzz.interp_membership(x_wet, wet_lo, wet_input)
wet_level_md = fuzz.interp_membership(x_wet, wet_md, wet_input)
wet_level_hi = fuzz.interp_membership(x_wet, wet_hi, wet_input)

temp_level_cold = fuzz.interp_membership(x_temp, temp_cold, temp_input)
temp_level_comf = fuzz.interp_membership(x_temp, temp_comf, temp_input)
temp_level_hot  = fuzz.interp_membership(x_temp, temp_hot, temp_input)

# -------------------------------
# 4) Rule base (AND = product)
# -------------------------------
def and_prod(a, b): return a * b # ใช้ AND แบบ product

# R1: wet=high & temp=cold       -> power=high
rule1 = np.fmin(and_prod(wet_level_hi, temp_level_cold), pow_hi)
# R2: wet=high & temp=comfort -> power=mediumhigh
rule2 = np.fmin(and_prod(wet_level_hi, temp_level_comf), pow_mh)
# R3: wet=high & temp=hot         -> power=mediumlow
rule3 = np.fmin(and_prod(wet_level_hi, temp_level_hot),  pow_ml)
# R4: wet=medium & temp=cold      -> power=mediumhigh
rule4 = np.fmin(and_prod(wet_level_md, temp_level_cold), pow_mh)
# R5: wet=medium & temp=comfort -> power=mediumlow
rule5 = np.fmin(and_prod(wet_level_md, temp_level_comf), pow_ml)
# R6: wet=medium & temp=hot       -> power=low
rule6 = np.fmin(and_prod(wet_level_md, temp_level_hot),  pow_lo)
# R7: wet=low (ไม่สน temp)       -> power=low
rule7 = np.fmin(wet_level_lo, pow_vl)

print(wet_level_lo, wet_level_md, wet_level_hi)
print(temp_level_cold, temp_level_comf, temp_level_hot)

# -------------------------------
# 5. Aggregate all outputs (or)
# -------------------------------
pow0 = np.zeros_like(x_pow)
aggregated = np.fmax(rule1,
              np.fmax(rule2,
              np.fmax(rule3,
              np.fmax(rule4,
              np.fmax(rule5,
              np.fmax(rule6, rule7))))))
# -------------------------------
# 6. Defuzzification
# -------------------------------
if np.sum(aggregated) == 0:
    power_result = 50  # ถ้าไม่มีค่า (input อยู่นอกช่วง) → ให้ค่ากลาง
else:
    power_result = fuzz.defuzz(x_pow, aggregated, 'centroid')
    #ใช้วิธี centroid (หาค่าเฉลี่ยแบบจุดศูนย์กลาง) → ได้ output เป็นค่า % ของกำลังไดร์

print(f"Input: Wet={wet_input}, Temp={temp_input}")
print(f"Output Power: {power_result:.2f} %")

# -------------------------------
# 7. Visualization
# -------------------------------
# 7.1. Plot membership functions ของ input/output
# -------------------------------
fig, (ax0, ax1, ax2) = plt.subplots(nrows=3, figsize=(8, 9))

# Wetness
ax0.plot(x_wet, wet_lo, 'b', linewidth=1.5, label='Low')
ax0.plot(x_wet, wet_md, 'g', linewidth=1.5, label='Medium')
ax0.plot(x_wet, wet_hi, 'r', linewidth=1.5, label='High')
ax0.set_title('Hair Wetness')
ax0.legend()

# Temperature
ax1.plot(x_temp, temp_cold, 'b', linewidth=1.5, label='Cold')
ax1.plot(x_temp, temp_comf, 'g', linewidth=1.5, label='Comfortable')
ax1.plot(x_temp, temp_hot, 'r', linewidth=1.5, label='Hot')
ax1.set_title('Room Temperature')
ax1.legend()

# Power
ax2.plot(x_pow, pow_vl, 'c', linewidth=1.5, label='Very Low')
ax2.plot(x_pow, pow_lo, 'b', linewidth=1.5, label='Low')
ax2.plot(x_pow, pow_ml, 'g', linewidth=1.5, label='Medium Low')
ax2.plot(x_pow, pow_mh, 'y', linewidth=1.5, label='Medium High')
ax2.plot(x_pow, pow_hi, 'r', linewidth=1.5, label='High')
ax2.set_title('Hairdryer Power')
ax2.legend()

for ax in (ax0, ax1, ax2):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()

plt.tight_layout()
plt.show()

# -------------------------------
# 7.2. Plot rule activation (output ของแต่ละ rule)
# -------------------------------
pow0 = np.zeros_like(x_pow)
fig, ax0 = plt.subplots(figsize=(8, 3))

# ใช้ colormap tab10 เพื่อให้สีไม่ซ้ำกัน
colors = plt.cm.tab10(np.linspace(0, 1, 7))

ax0.fill_between(x_pow, pow0, rule1, facecolor=colors[0], alpha=0.7, label='Rule1')
ax0.fill_between(x_pow, pow0, rule2, facecolor=colors[1], alpha=0.7, label='Rule2')
ax0.fill_between(x_pow, pow0, rule3, facecolor=colors[2], alpha=0.7, label='Rule3')
ax0.fill_between(x_pow, pow0, rule4, facecolor=colors[3], alpha=0.7, label='Rule4')
ax0.fill_between(x_pow, pow0, rule5, facecolor=colors[4], alpha=0.7, label='Rule5')
ax0.fill_between(x_pow, pow0, rule6, facecolor=colors[5], alpha=0.7, label='Rule6')
ax0.fill_between(x_pow, pow0, rule7, facecolor=colors[6], alpha=0.7, label='Rule7')

# เส้น MF ของ Output ทั้ง 5 ระดับ
ax0.plot(x_pow, pow_vl, 'c--', linewidth=0.8, label='Very Low')
ax0.plot(x_pow, pow_lo, 'b--', linewidth=0.8, label='Low')
ax0.plot(x_pow, pow_ml, 'g--', linewidth=0.8, label='Medium Low')
ax0.plot(x_pow, pow_mh, 'y--', linewidth=0.8, label='Medium High')
ax0.plot(x_pow, pow_hi, 'r--', linewidth=0.8, label='High')

ax0.set_title('Output membership activity (Hairdryer Power)')
ax0.legend(ncol=3, fontsize=8)

for ax in (ax0,):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()

plt.tight_layout()
plt.show()

# -------------------------------
# 7.3. Plot aggregated + defuzzified result
# -------------------------------
fig, ax0 = plt.subplots(figsize=(8, 3))

# เส้น MF ของ Output ทั้ง 5 ระดับ
ax0.plot(x_pow, pow_vl, 'c--', linewidth=0.8, label='Very Low')
ax0.plot(x_pow, pow_lo, 'b--', linewidth=0.8, label='Low')
ax0.plot(x_pow, pow_ml, 'g--', linewidth=0.8, label='Medium Low')
ax0.plot(x_pow, pow_mh, 'y--', linewidth=0.8, label='Medium High')
ax0.plot(x_pow, pow_hi, 'r--', linewidth=0.8, label='High')

# พื้นที่ aggregated + เส้น defuzz
ax0.fill_between(x_pow, pow0, aggregated, facecolor='orange', alpha=0.6, label='Aggregated')
ax0.plot([power_result, power_result], [0, 1], 'k', linewidth=1.2, alpha=0.9, label='Defuzzified')

ax0.set_title('Aggregated membership and result (Hairdryer Power)')
ax0.legend(ncol=3, fontsize=8)

for ax in (ax0,):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()

plt.tight_layout()
plt.show()

