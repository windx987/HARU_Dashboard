# Report: F1 Evaluation Test Sets and Sample Counts

## 1. Objective
เอกสารฉบับนี้สรุปผลจากสองประเด็นก่อนหน้า ได้แก่

1. ชุด `test set` ที่ใช้ในการประเมินค่า F1
2. จำนวน `samples` ที่ใช้จริงในการประเมินโมเดล

การสรุปนี้อ้างอิงจาก workflow ของ `Fulldata` ในโฟลเดอร์ `3_knn_lda_classifier_web` และไฟล์ผลลัพธ์ `f1_test_folds_listing.csv`

## 2. Important Note
การประเมินค่า F1 ในงานนี้ **ไม่ได้ใช้ test set ชุดเดียวแบบ fixed hold-out**

แต่ใช้วิธี:

1. `Stratified 5-Fold Cross Validation`
2. แต่ละ sample จะถูกใช้เป็น test exactly 1 ครั้ง
3. แต่ละ fold จะรักษาสัดส่วน `good` และ `bad` ให้สมดุลใกล้เคียงกัน

ดังนั้นเวลาอธิบาย “test set ที่ใช้คำนวณ F1” ต้องหมายถึง **test folds ทั้ง 5 ชุดรวมกัน**

## 3. Number of Samples

### 3.1 Combined evaluation on Fulldata
จำนวนตัวอย่างที่ใช้ประเมินหลักมีดังนี้

1. Total samples: `138`
2. `good`: `69`
3. `bad`: `69`

แยกตามแหล่งข้อมูล

1. `export`: `36`
2. `nano`: `102`

### 3.2 How one sample was defined
นิยามของ 1 sample คือ

1. สำหรับ `export`: 1 `round_id` = 1 sample
2. สำหรับ `nano`: โดยทั่วไป 1 ไฟล์ = 1 sample เพราะส่วนใหญ่มี `round_id` เดียว

### 3.3 Raw rows before aggregation
จำนวนแถวข้อมูลดิบก่อนสรุปเป็น sample คือ

1. selected `export` rows: `21,526`
2. `nano` rows: `202,286`

ข้อสำคัญคือ โมเดล **ไม่ได้ประเมินบน 202,286 แถวโดยตรง**
แต่ประเมินบน `138` aggregated samples ที่ได้หลังสรุปข้อมูลเป็นรายรอบ

## 4. Test Sets Used for F1

### 4.1 Main evaluation: `combined_cv`
การประเมินหลักของค่า F1 และ accuracy ใช้ `Stratified 5-Fold CV` บน `138` samples

ขนาดของ test folds คือ

1. Fold 1: `28`
2. Fold 2: `28`
3. Fold 3: `28`
4. Fold 4: `27`
5. Fold 5: `27`

รวมทั้งหมด `138` test appearances ซึ่งเท่ากับจำนวน sample ทั้งชุดพอดี

### 4.2 Class balance inside each fold

| Fold | Test samples | Good | Bad |
| --- | ---: | ---: | ---: |
| 1 | 28 | 14 | 14 |
| 2 | 28 | 14 | 14 |
| 3 | 28 | 14 | 14 |
| 4 | 27 | 14 | 13 |
| 5 | 27 | 13 | 14 |

ผลนี้แสดงว่า stratified split ทำให้แต่ละ fold มีสมดุลของคลาสดีมาก

### 4.3 Source balance inside each fold

| Fold | Export | Nano |
| --- | ---: | ---: |
| 1 | 12 | 16 |
| 2 | 6 | 22 |
| 3 | 7 | 21 |
| 4 | 4 | 23 |
| 5 | 7 | 20 |

จะเห็นว่า test folds มีสัดส่วน `nano` มากกว่า `export` เพราะชุดข้อมูลรวมมี `nano` มากกว่าตั้งแต่ต้น

## 5. Source-specific evaluations

### 5.1 `export_only_cv`
เมื่อประเมินเฉพาะข้อมูล `export`

1. Total samples: `36`
2. Fold sizes: `8, 7, 7, 7, 7`

รายละเอียดราย fold

| Fold | Test samples | Good | Bad |
| --- | ---: | ---: | ---: |
| 1 | 8 | 4 | 4 |
| 2 | 7 | 4 | 3 |
| 3 | 7 | 4 | 3 |
| 4 | 7 | 3 | 4 |
| 5 | 7 | 3 | 4 |

### 5.2 `nano_only_cv`
เมื่อประเมินเฉพาะข้อมูล `nano`

1. Total samples: `102`
2. Fold sizes: `21, 21, 20, 20, 20`

รายละเอียดราย fold

| Fold | Test samples | Good | Bad |
| --- | ---: | ---: | ---: |
| 1 | 21 | 10 | 11 |
| 2 | 21 | 11 | 10 |
| 3 | 20 | 10 | 10 |
| 4 | 20 | 10 | 10 |
| 5 | 20 | 10 | 10 |

## 6. Interpretation
จากผลข้างต้น สามารถสรุปสาระสำคัญได้ดังนี้

1. ค่า F1 ของโมเดลหลักมาจากการรวมผลทำนายจาก test folds ทั้ง 5 fold ไม่ใช่จาก test set เดี่ยว
2. จำนวน samples ที่ใช้ประเมินจริงคือ `138` ไม่ใช่จำนวนแถวข้อมูลดิบ
3. ชุดข้อมูลมีความสมดุลระหว่าง `good` และ `bad` ที่ระดับ sample (`69/69`)
4. อย่างไรก็ตาม มีความไม่สมดุลในเชิง source เพราะ `nano` มี `102` samples ขณะที่ `export` มี `36`
5. ความไม่สมดุลในเชิง source นี้ช่วยอธิบายได้ว่าทำไมต้องดูผล `combined`, `export_only`, และ `nano_only` แยกกัน

## 7. File Reference
ไฟล์อ้างอิงที่เก็บรายชื่อ test set ทั้งหมดแบบราย sample คือ

[f1_test_folds_listing.csv](</g:/My Drive/1_ColabNotebooks/SuperAiEngeneerSS6_GGdrive/_LV2Onsite/3_/ProjectConnectCould/Project/_posture/DataOldAndMiddle/3_knn_lda_classifier_web/fulldata_analysis_output/f1_test_folds_listing.csv>)

ไฟล์นี้ประกอบด้วยคอลัมน์

1. `evaluation`
2. `fold`
3. `sample_id`
4. `label`
5. `source`
6. `file_name`
7. `round_id`
8. `row_count`

## 8. Conclusion
สรุปสั้นที่สุดคือ

1. ค่า F1 หลักถูกประเมินบน `138` samples
2. ใช้ `Stratified 5-Fold Cross Validation`
3. test fold sizes คือ `28, 28, 28, 27, 27`
4. ทุก sample ถูกใช้เป็น test 1 ครั้ง
5. การอธิบายผล F1 ต้องมองเป็น “ผลรวมจากทั้ง 5 folds” ไม่ใช่ test set เดี่ยว
