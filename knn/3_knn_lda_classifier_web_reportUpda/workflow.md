# Workflow ของโค้ดในโฟลเดอร์ `3_knn_lda_classifier`

## 1. ภาพรวม
โค้ดในโฟลเดอร์นี้ใช้แนวคิด `LDA + KNN` เพื่อจำแนกท่าทาง `good` และ `bad` จากข้อมูลเซนเซอร์ โดยแบ่งการใช้งานออกเป็น 2 กลุ่มหลัก

1. งานสร้าง classifier แบบหน้าเว็บจากข้อมูลรูปแบบเดิม
2. งานวิเคราะห์โฟลเดอร์ข้อมูลจริง เช่น `DATA` และ `Fulldata`

โฟลว์หลักของทุกงานคือ

1. อ่านไฟล์ CSV
2. จัดกลุ่มข้อมูลตาม `round_id`
3. สกัด feature รายรอบด้วยค่า `mean` และ `std`
4. ทำ normalization
5. ลดมิติด้วย `LDA`
6. จำแนกด้วย `KNN`
7. สรุปผลเป็นไฟล์ HTML, PNG, JSON หรือ CSV ตามชนิดของสคริปต์

## 2. ไฟล์หลักในโฟลเดอร์

1. `build_lda_knn_classifier.py`
   ใช้สร้าง classifier แบบ self-contained HTML จากข้อมูลชุดดั้งเดิม
2. `plot_lda_knn_projection.py`
   ใช้สร้างภาพสรุปการกระจายของข้อมูลบนแกน LDA
3. `analyze_data_folder_lda_knn.py`
   ใช้วิเคราะห์โฟลเดอร์ข้อมูลจริง เช่น `DATA` และ `Fulldata`
4. `posture_classifier_lda_knn.html`
   ผลลัพธ์ classifier แบบหน้าเว็บที่ถูก generate จาก build script
5. `report.md`
   รายงานผลวิเคราะห์ชุด `Fulldata`

## 3. Workflow ของ `build_lda_knn_classifier.py`
สคริปต์นี้ออกแบบมาสำหรับ workflow ดั้งเดิมที่ใช้ข้อมูลในโฟลเดอร์ `posture_data`

### ลำดับการทำงาน
1. หาไฟล์ `good` และ `bad` ที่เหมาะสมจาก `posture_data/exports` หรือ `posture_data`
2. อ่านข้อมูล CSV และจัดกลุ่มตาม `round_id`
3. สกัด feature 14 มิติจากแต่ละรอบ
   7 ค่าเฉลี่ยของตัวแปรเซนเซอร์
   7 ค่าเบี่ยงเบนมาตรฐานของตัวแปรเซนเซอร์
4. แบ่งรอบ train/test ตามชุด `TRAIN_ROUNDS` และ `TEST_ROUNDS`
5. คำนวณค่า mean/std ของ feature บน train set เพื่อใช้ทำ z-score normalization
6. ฝึก `LinearDiscriminantAnalysis`
7. แปลง sample ทุกตัวเป็น score บนแกน LDA 1 มิติ
8. ทดลอง `K = 1..5`
9. เลือกค่า K ที่ให้ผลดีที่สุดบน test set
10. สร้างไฟล์ `posture_classifier_lda_knn.html`

### จุดสำคัญ
1. สคริปต์นี้ยังใช้ `distance_cm`
2. เหมาะกับ schema เดิมที่มีตัวแปรครบ 7 ตัว
3. ไม่ได้ออกแบบมาเพื่อรวมไฟล์ `nano33ble` จำนวนมากโดยตรง

## 4. Workflow ของ `plot_lda_knn_projection.py`
สคริปต์นี้ใช้แนวคิดเดียวกับ build script แต่เน้นการสร้างภาพอธิบายโมเดล

### ลำดับการทำงาน
1. อ่านข้อมูลชุดเดียวกับ build script
2. สกัด feature รายรอบ
3. ทำ normalization
4. ฝึก LDA
5. ทดลอง KNN หลายค่า
6. เลือก K ที่ดีที่สุด
7. วาดกราฟ 2 ส่วน
   การกระจาย sample บนแกน LDA
   ความสัมพันธ์ระหว่าง test sample กับ nearest neighbors
8. บันทึกผลเป็นไฟล์ PNG

## 5. Workflow ของ `analyze_data_folder_lda_knn.py`
สคริปต์นี้เป็นตัววิเคราะห์หลักสำหรับโฟลเดอร์ข้อมูลจริง เช่น `DATA` และ `Fulldata`

### อินพุต
รองรับการระบุพาธผ่าน command line

```bash
python analyze_data_folder_lda_knn.py --data-dir ..\Fulldata --output-dir .\fulldata_analysis_output
```

ถ้าไม่ระบุ `--data-dir` จะใช้ค่าเริ่มต้นเป็นโฟลเดอร์ `DATA`

### ลำดับการทำงาน
1. รับค่า `data_dir` และ `output_dir`
2. สแกนหาไฟล์ `exports good...`, `exports bad...` และ `*nano33ble*.csv`
3. เลือกไฟล์ `exports` ชุดสุดท้ายของแต่ละคลาส
   เหตุผลคือไฟล์ `exports` เป็นไฟล์สะสม ถ้าใช้ทุกไฟล์จะเกิดข้อมูลซ้ำ
4. อ่านทุกไฟล์ `nano33ble`
5. จัดกลุ่มข้อมูลตาม `round_id`
6. สกัด feature จาก 6 แกน IMU ที่มีอยู่ครบทุกไฟล์
   `roll_dps`
   `pitch_dps`
   `yaw_dps`
   `accel_x_g`
   `accel_y_g`
   `accel_z_g`
7. ไม่ใช้ `distance_cm`
   เหตุผลคือข้อมูล `nano33ble` ไม่มีค่าคอลัมน์นี้
8. สร้าง feature 12 มิติต่อ sample
   6 mean
   6 std
9. ประเมินโมเดลด้วย `Stratified 5-Fold Cross Validation`
10. ทดลอง `K = 1..5`
11. เลือก K ที่ดีที่สุดจาก accuracy
12. ฝึก LDA บนข้อมูลทั้งหมดเพื่อคำนวณ score และ coefficient สำหรับการสรุปผล
13. แยกประเมินผล 3 ระดับ
   ผลรวมทุก sample
   ผลแยกตาม source (`export`, `nano`)
   ผล cross-source (`export -> nano`, `nano -> export`)
14. เขียนไฟล์ผลลัพธ์

## 6. โครงสร้าง feature
แต่ละ sample แทน 1 รอบของข้อมูล และมี feature ดังนี้

1. `roll_dps_mean`
2. `pitch_dps_mean`
3. `yaw_dps_mean`
4. `accel_x_g_mean`
5. `accel_y_g_mean`
6. `accel_z_g_mean`
7. `roll_dps_std`
8. `pitch_dps_std`
9. `yaw_dps_std`
10. `accel_x_g_std`
11. `accel_y_g_std`
12. `accel_z_g_std`

## 7. ไฟล์ผลลัพธ์จาก `analyze_data_folder_lda_knn.py`
เมื่อรันสคริปต์นี้ จะได้ผลลัพธ์หลัก 3 ไฟล์

1. `combined_lda_knn_metrics.json`
   เก็บ summary ของ dataset, accuracy, confusion matrix, top features, และ misclassified samples
2. `combined_lda_knn_predictions.csv`
   เก็บผลทำนายราย sample
3. `combined_lda_knn_projection.png`
   เก็บภาพสรุปการกระจายบนแกน LDA และ performance summary

## 8. Workflow ของการใช้งานกับ `Fulldata`
สำหรับงานล่าสุดในโฟลเดอร์นี้ ใช้ workflow ดังนี้

1. รัน

```bash
python analyze_data_folder_lda_knn.py --data-dir ..\Fulldata --output-dir .\fulldata_analysis_output
```

2. สคริปต์จะเลือก
   ไฟล์ `exports good_posture_photo_rounds_20260527_160635.csv`
   ไฟล์ `exports bad_posture_photo_rounds_20260527_161007.csv`
   และไฟล์ `nano33ble` ทั้งหมดใน `Fulldata`
3. สร้างผลลัพธ์ไว้ใน `fulldata_analysis_output`
4. สรุปรายงานเชิงวิทยาศาสตร์ไว้ใน `report.md`

## 9. จุดตัดสินใจสำคัญในระบบ

1. ถ้าไฟล์เป็น `exports`
   ใช้เฉพาะไฟล์สุดท้ายต่อคลาส เพื่อเลี่ยงข้อมูลซ้ำ
2. ถ้าไฟล์เป็น `nano33ble`
   ใช้ทุกไฟล์เป็นตัวอย่างอิสระ
3. ถ้ามีคอลัมน์ `distance_cm` ไม่ครบทุกไฟล์
   ตัดคอลัมน์นี้ออกจากการวิเคราะห์รวม
4. ถ้าค่า `K` ให้ accuracy เท่ากัน
   เลือก K ที่มากกว่า ตาม logic ของสคริปต์

## 10. คำสั่งใช้งานที่พบบ่อย

### วิเคราะห์ `DATA`
```bash
python analyze_data_folder_lda_knn.py
```

### วิเคราะห์ `Fulldata`
```bash
python analyze_data_folder_lda_knn.py --data-dir ..\Fulldata --output-dir .\fulldata_analysis_output
```

### สร้าง classifier HTML แบบดั้งเดิม
```bash
python build_lda_knn_classifier.py
```

### สร้างกราฟ projection แบบดั้งเดิม
```bash
python plot_lda_knn_projection.py
```

## 11. สรุปสั้น
ถ้ามองแบบย่อ โค้ดชุดนี้ทำงานตามสายดังนี้

`CSV หลายไฟล์ -> group by round_id -> mean/std features -> normalize -> LDA -> KNN -> metrics/plot/report`

สำหรับงานวิเคราะห์ข้อมูลจริงในตอนนี้ ควรใช้ `analyze_data_folder_lda_knn.py` เป็นสคริปต์หลัก และใช้ `build_lda_knn_classifier.py` กับ `plot_lda_knn_projection.py` สำหรับ workflow ดั้งเดิมที่อาศัยข้อมูล schema เก่าเป็นหลัก
