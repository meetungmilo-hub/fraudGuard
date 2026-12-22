# FraudGuard

FraudGuard ศึกษาการตรวจจับธุรกรรมเสี่ยงแบบ real-time ด้วยข้อมูลจำลอง PaySim เพื่อเตรียมพัฒนา API ในอนาคต

- [Phase 1 · Data Understanding](notebooks/01_data_understanding.ipynb) สำรวจข้อมูลและการกระจายของ fraud
- [Phase 2 · Feature Engineering & Fraud Risk Analysis](notebooks/02_feature_engineering.ipynb) สร้าง 7 features สำหรับ TRANSFER และ CASH_OUT แบ่งตาม step ที่พบในสัดส่วน 70/15/15 วิเคราะห์ fraud rate และ risk lift เฉพาะ train แล้วเปรียบเทียบกฎโอนหรือถอนหมดบัญชี กฎที่เพิ่มเงื่อนไข TRANSFER และกฎที่เพิ่มเงื่อนไขยอดผู้รับเป็นศูนย์บน validation เก็บ test ไว้สำหรับประเมินภายหลัง

## วิธีรัน Phase 2

วางไฟล์ PaySim ที่มีชื่อคอลัมน์เดิมไว้ที่ `data/raw/paysim.csv` ในเครื่อง จากโฟลเดอร์หลักของโปรเจกต์ ใช้ Python environment ที่แยกไว้แล้วรัน

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m jupyter lab notebooks/02_feature_engineering.ipynb
```

เลือก Run All เพื่อสร้างตารางและกราฟจากข้อมูลในเครื่อง

## ผล Phase 2 จาก PaySim

หลังกรองเหลือ 2,770,409 รายการ อัตรา fraud ใน train, validation และ test เท่ากับ 0.2178%, 1.4993% และ 3.2966% ตามลำดับ การแบ่งตามเวลาให้จำนวนรายการต่างกันมากในแต่ละช่วง

ใน train รายการที่ใช้ยอดคงเหลือทั้งหมดจากบัญชีที่มียอดบวกมีป้าย fraud ทั้ง 5,654 รายการ คิดเป็น risk lift 459.04 เท่าเมื่อเทียบกับอัตราฐานของ train บน validation กฎนี้ตรวจพบ 1,161 จาก 1,180 รายการ โดยไม่มี false positive การเพิ่มเงื่อนไข TRANSFER หรือยอดผู้รับเป็นศูนย์ลดจำนวนที่ตรวจพบเหลือ 574 และ 752 รายการตามลำดับ ผลนี้อาจสะท้อนวิธีจำลองข้อมูล จึงยังสรุปไม่ได้ว่าจะไม่มีการเตือนผิดในระบบจริง

ฟังก์ชัน [build_features](src/features.py) รับ pandas DataFrame หนึ่งแถวหรือหลายแถว ใช้เฉพาะ step, type, amount, oldbalanceOrg และ oldbalanceDest โดยไม่ต้องมี label หรือยอดหลังทำรายการ ดูตัวอย่างการทดสอบได้ใน [tests/test_features.py](tests/test_features.py)
