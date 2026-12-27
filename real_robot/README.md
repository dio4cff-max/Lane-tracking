# ทดสอบบนหุ่นจริง (real_robot/)

ชุดเครื่องมือสำหรับนำ `hdm_node` ไปวิ่งบนหุ่นจริง ใช้ได้กับหุ่นทุกตัวที่มี 3D LiDAR (`PointCloud2`), `/odom` และฐานที่รับ `geometry_msgs/Twist` สร้างเมื่อ 2026-12-09 ยังไม่ได้ลองกับหุ่นจริง ทดสอบแล้วกับข้อมูลสังเคราะห์ และกับ bag ของ Gazebo ที่เล่นแทนหุ่น

```
LiDAR driver ─┐
odom (base) ──┼─> hdm_node ──/hdm/cmd_vel──> safety_gate ──/cmd_vel──> base
camera ───────┘   (camera_lane_node, lane_monitor_node)  ^ /safety/enable (safety_console.py)
```

| ไฟล์ | หน้าที่ | ทดสอบแล้ว |
|---|---|---|
| `safety_gate.py` | ด่านระหว่าง hdm_node กับฐาน หุ่นจะขยับได้ก็ต่อเมื่อครบทุกข้อ: ผู้คุมกด run (heartbeat ต้องอายุไม่เกิน 0.5 s), ไม่มี e-stop, และคำสั่ง hdm, LiDAR, odom ยังสด จำกัดความเร็วและความเร่งต่ำกว่า hdm.yaml ได้ หยุดแบบ ramp ไม่กระชาก มี `--mode shadow` (hdm คิดแต่หุ่นไม่ขยับ) และ `--min-turn-radius` สำหรับฐาน Ackermann | `test_safety_gate.py` ผ่าน 6 ข้อ; เล่น bag ของ Gazebo: shadow ไม่ขยับเลย, drive ส่งคำสั่งต่อแบบจำกัดค่า และหยุดเมื่อ heartbeat หาย |
| `safety_console.py` | terminal ของผู้คุม: space = run/hold, e = e-stop, r = reset, q = ออก ถ้าโปรแกรมนี้ตายหรือหลุดจาก ROS หุ่นหยุดเอง | compile แล้ว |
| `calibrate_mount.py` | หาตำแหน่งติด LiDAR (`mount.*`) จาก bag ที่วิ่งจริง: ความสูง, roll, pitch จาก plane ของพื้น; yaw และ y (และ x) จาก hand-eye calibration 2D (ICP ของ scan เทียบกับ odom) | สังเคราะห์ (ติดเยื้อง 0.3 m, หมุน 3°, odom scale ผิด 1%): y 0.296, yaw 2.84°, z/roll/pitch ตรง; bag Gazebo (ค่าจริง 0, 0): y +0.001, yaw −0.04°, z 0.446 (จริง 0.45); **x หาได้ไม่แม่น (0.158 จริง 0.2) ให้วัดด้วยตลับเมตรแล้วใส่ `--mount-x`** |
| `preflight.py` | ตรวจก่อนวิ่ง: อัตรา LiDAR/odom/กล้อง, field ของ cloud, เวลา stamp, **ความสูงและความเอียงของพื้นต้องตรงกับ `mount.*`**, หุ่นต้องจอดนิ่ง, ไม่มีใครส่ง `/cmd_vel` นอกจาก gate | ใช้กับ bag Gazebo: จับได้ถูกว่าหุ่นไม่ได้จอดนิ่ง (FAIL) และ stamp เป็นเวลา sim (WARN) |
| `record.sh` | อัด bag (mcap) ทุก topic ที่ต้องใช้ replay และประเมินผล | – |
| `make_params.py`, `robot_template.yaml` | params.yaml = hdm.yaml + hospital.yaml + robot.yaml (วัดจริง) + mount.yaml (calibrate) | hdm_core อ่านผ่าน |
| `run_real.sh NAME` | เปิดทั้งชุดตามลำดับ: gate (หยุดไว้ก่อน) → preflight (FAIL = ไม่เริ่ม) → recorder → กล้อง → hdm_node; log ทั้งหมดลง `runs/วันเวลา_NAME/` | ลองกับ bag Gazebo ทั้ง shadow และ drive |
| `../hdm_core/examples/replay_scans.rs --time` | จับเวลา hdm_core ต่อ scan บนเครื่องของหุ่น (Pi 5 / Celeron) ด้วย bag จริง | laptop (ขณะ Gazebo รันอยู่): เฉลี่ย 0.29 ms, สูงสุด 0.64 ms |
| `../hdm_sim/scripts/bag_to_scans.py` | bag → scans.bin สำหรับ calibrate และ replay (`--points`, `--odom` ตั้งชื่อ topic ได้) | – |

## แผนทดสอบเป็นขั้น

ต้องผ่านขั้นก่อนหน้าก่อนขึ้นขั้นถัดไป ทุกขั้นต้องอัด bag ไว้ เพราะเป็นข้อมูลสำหรับเปเปอร์

| ขั้น | ทำอะไร | ผ่านเมื่อ | ตัวเลขที่ได้ |
|---|---|---|---|
| 0 โต๊ะ | driver ของ LiDAR/ฐาน/กล้องขึ้นครบ, `preflight.py` (ยังไม่ได้ calibrate ให้ใช้ค่าตลับเมตร) | ไม่มี FAIL ยกเว้นเรื่อง mount | – |
| 1 calibrate | ลานโล่งพื้นเรียบ ข้างๆ มีผนัง/เสา เข็นหรือ teleop ~1 นาที มีช่วงตรงและเลี้ยวทั้งซ้ายและขวา → `record.sh` → `bag_to_scans.py` → `calibrate_mount.py --mount-x X` | ผลใกล้ตลับเมตร (y ±3 cm, yaw ±1°); `preflight.py` ด้วย mount ใหม่ผ่าน | ค่า mount (เทียบกับ mis-mount ในเปเปอร์) |
| 2 shadow | `MODE=shadow run_real.sh` แล้วเข็นหรือ teleop ตาม route จริง (ทางเดินของ lab หรือบางช่วงของโรงพยาบาลที่ได้รับอนุญาต) | hdm ไม่เบรกหลอก (`/hdm/state`), เห็นเสา, เลี้ยวถูกที่ | **bag LiDAR จริงชุดแรก** → replay offline: drop-off หลอก/scan, ความผิดพลาดของ level, ระยะที่ตรวจเจอทางแยก, เวลา/scan บนเครื่องหุ่น |
| 3 ขับเองในที่ปิด | `MODE=drive MAX_SPEED=0.3` ทางเดิน lab ไม่มีคน ผู้คุมถือ console + e-stop ฮาร์ดแวร์ | ถึงปลายทางโดยไม่ต้องกด e-stop, ≥ 5 รอบ | อัตราสำเร็จ, ระยะเบี่ยงจากเลน, จำนวนเบรกฉุกเฉิน |
| 4 ทางเดินจริงบางช่วง | 1–2 leg ช่วงคนน้อย มี safety operator เดินตาม (ต้องได้อนุญาตจากโรงพยาบาล) | เหมือนขั้น 3 + ระยะห่างคน ≥ ที่ตั้งไว้ | ตัวเลขชุดเดียวกับใน sim → เทียบ sim-to-real |
| 5 route เต็ม + baseline | route 361 m หลายรอบ และ Nav2 + AMCL บนหุ่นตัวเดียวกัน | – | ตารางหลักของเปเปอร์บนหุ่นจริง |

**วัดระยะเบี่ยงจากเลนบนหุ่นจริง (ไม่มี ground truth):** (ก) ตัวเฝ้าเลนของกล้อง (`lane.csv`) ซึ่งเป็นตัววัดเดียวกับใน sim; (ข) AMCL บนแผนที่ของ lab ([lab_robot](../lab_robot/README.md) ครอบคลุม leg 3–6) ใช้เป็น reference อิสระ แต่ต้องมี 2D LiDAR หรือ scan ที่ตัดเป็น 2D; (ค) เทปหรือชอล์กบนพื้นที่ระยะรู้ค่าแล้วถ่ายวิดีโอ

## เรื่องที่ยังเปิดอยู่

- **ฐาน Ackermann (เช่น Rhino, R_min ≈ 1.2 m):** gate จำกัด |w| ≤ |v|/R และไม่ให้หมุนอยู่กับที่ แต่ hdm_core ยังไม่รู้รัศมีเลี้ยว ใน bag Gazebo ตอนเลี้ยว hdm สั่ง w −0.6 ที่ v 0.25 (รัศมี ~0.4 m) ถ้าใช้ Ackermann ต้องเพิ่ม `robot.min_turn_radius` ใน hdm_core ให้วางแผนโค้งกว้างตั้งแต่แรก แล้วทดสอบใน Rust sim และ Gazebo ก่อน
- **Rhino มีแค่ 2D LiDAR:** ใช้กับ pipeline นี้ไม่ได้ (ต้องเห็นพื้น ขอบฟุตบาท และ drop-off) ต้องติด 3D LiDAR เพิ่ม
- **กล้อง:** ต้องมี `CAMERA_CONFIG` ของกล้องตัวจริง (intrinsics, ตำแหน่ง, pitch) ตอนนี้มีแค่ของ Gazebo
- **e-stop ฮาร์ดแวร์บังคับต้องมี:** gate เป็นแค่ซอฟต์แวร์
- **การทดสอบในโรงพยาบาล:** ต้องได้รับอนุญาตก่อน และภาพที่มีคนต้องเก็บในเครื่องเท่านั้น (กติกาเดียวกับคลิปเดิม)
