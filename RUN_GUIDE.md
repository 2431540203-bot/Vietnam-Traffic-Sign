# HƯỚNG DẪN CHẠY — Vietnam Traffic Sign (YOLOv8-OBB)

## 0. Project này làm gì

Nhận diện **biển báo giao thông Việt Nam** bằng mô hình **YOLOv8-OBB** (Oriented Bounding Box —
khung bao xoay theo góc nghiêng của biển, tốt hơn khung chữ nhật thường).

- **56 lớp** biển báo, đặt mã theo QCVN 41 (DP-135, P-102, W-201a, R-301c…)
- **9.635 ảnh** đã gán nhãn (train 6.750 / valid 1.922 / test 963), xuất từ Roboflow
- **`best.pt`** (6,1 MB) là trọng số đã train xong — **không cần train lại**

| File / thư mục | Vai trò |
|---|---|
| `app.py` | **Web app Streamlit**: nhận diện qua webcam hoặc ảnh tải lên, có hiện tên tiếng Việt |
| `main.py` | **App desktop**: mở webcam bằng OpenCV, cửa sổ riêng, bấm `q` để thoát |
| `best.pt` | Trọng số mô hình đã train (dùng cho cả 2 app) |
| `yolov8n-obb.pt` | Trọng số gốc COCO dùng làm điểm khởi đầu khi train |
| `data.yaml` | Khai báo đường dẫn dataset + tên 56 lớp |
| `train/`, `valid/`, `test/` | Dataset (ảnh JPG + nhãn `.txt` dạng OBB: `class x1 y1 x2 y2 x3 y3 x4 y4`) |
| `runs/obb/predict/` | **963 ảnh kết quả** đã chạy dự đoán trên tập test — dùng cho báo cáo |
| `runs/obb/train/` | Log + ảnh batch của lần train (không có file `results.csv`) |

---

## 1. Yêu cầu môi trường

- Windows, đã có Python. Trên máy này: **Python 3.13.15** (`D:\Program Files (x86)\python.exe`).
- Có webcam nếu muốn demo trực tiếp.
- Dung lượng trống: cần khoảng **2 GB** (torch + opencv + streamlit), dataset đã có sẵn 0,7 GB.
- Máy **không có GPU NVIDIA** → chạy bằng CPU. Vẫn chạy được, chỉ chậm hơn (xem mục 6).

> ⚠️ **Quan trọng:** phải `cd` vào đúng thư mục chứa `best.pt`. Trong code, đường dẫn là
> `YOLO("best.pt")` — đường dẫn **tương đối**, chạy sai thư mục sẽ báo `FileNotFoundError`.
> Lưu ý thư mục bị lồng hai cấp:
> `...\Vietnam-Traffic-Sign-main\Vietnam-Traffic-Sign-main\`

---

## 2. Cài đặt (làm 1 lần)

Mở **PowerShell** và chạy từng dòng:

```powershell
cd "D:\code\python.ai\NDBBGT\Vietnam-Traffic-Sign-main\Vietnam-Traffic-Sign-main"

# tạo môi trường ảo để không làm bẩn Python hệ thống
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn `Activate.ps1` (lỗi *running scripts is disabled*), chạy một lần:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Lần cài đầu sẽ tải khá lâu (torch ~250 MB). Cài xong kiểm tra:

```powershell
python -c "import torch, ultralytics, cv2, streamlit; print(torch.__version__, ultralytics.__version__)"
```

---

## 3. Cách chạy số 1 — Web app (Streamlit) ⭐ khuyến nghị khi demo

```powershell
cd "D:\code\python.ai\NDBBGT\Vietnam-Traffic-Sign-main\Vietnam-Traffic-Sign-main"
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Trình duyệt tự mở `http://localhost:8501`. Trên giao diện:

1. Sidebar trái: kéo **Ngưỡng tin cậy** (mặc định 0.15 — khá nhạy, muốn chắc hơn thì 0.4–0.6).
2. Chọn **Webcam Trực Tiếp** → tick **Bật Camera** → đưa biển báo trước camera.
3. Hoặc chọn **Tải Ảnh Lên** → chọn file JPG/PNG → xem 2 khung *Ảnh gốc* và *Kết quả nhận diện*.

Dừng server: `Ctrl + C` trong PowerShell.

---

## 4. Cách chạy số 2 — App desktop (webcam, OpenCV)

```powershell
cd "D:\code\python.ai\NDBBGT\Vietnam-Traffic-Sign-main\Vietnam-Traffic-Sign-main"
.\.venv\Scripts\Activate.ps1
python main.py
```

Cửa sổ camera hiện ra, khung xoay màu xanh + nhãn vàng. Bấm **`q`** để thoát.

Cách này nhẹ hơn Streamlit (không qua trình duyệt), nhưng chỉ hiện **mã lớp** (`P-102`),
không hiện tên tiếng Việt như `app.py`.

---

## 5. Chạy không cần webcam (dùng ảnh có sẵn — tiện khi thuyết trình)

Chạy dự đoán hàng loạt trên tập test rồi mở thư mục kết quả:

```powershell
.\.venv\Scripts\Activate.ps1
yolo obb predict model=best.pt source=test/images conf=0.25 save=true name=demo
```

Ảnh có khung vẽ sẽ nằm ở `runs\obb\demo\`. Ngoài ra thư mục `runs\obb\predict\` **đã có sẵn
963 ảnh** chạy trước đó — mở xem được ngay, không cần cài gì.

Dự đoán **một ảnh** bất kỳ:

```powershell
yolo obb predict model=best.pt source="duong_dan_anh.jpg" conf=0.25 save=true
```

---

## 6. Tốc độ trên máy không có GPU

Máy này không có NVIDIA GPU nên suy luận chạy bằng CPU. Với `yolov8n-obb` ở `imgsz=640`:
khoảng **3–8 FPS** → webcam sẽ hơi giật nhưng vẫn nhận diện được.

Muốn mượt hơn khi demo, sửa trong `app.py` (dòng 97) và `main.py` (dòng 30), thêm `imgsz=480`:

```python
results = model.predict(source=frame, conf=conf_threshold, stream=True, verbose=False, imgsz=480)
```

---

## 7. Train lại (chỉ khi thực sự cần)

Cấu hình lần train trước (xem `runs/obb/train/args.yaml`):

| Tham số | Giá trị |
|---|---|
| Model gốc | `yolov8n-obb.pt` |
| epochs | 100 |
| imgsz | 640 |
| batch | 16 |
| optimizer | auto |
| patience | 100 |

Lệnh train lại:

```powershell
yolo obb train model=yolov8n-obb.pt data=data.yaml epochs=100 imgsz=640 batch=16
```

> ⚠️ Trên CPU, 100 epochs với 6.750 ảnh sẽ mất **nhiều ngày**. `best.pt` đã có sẵn nên
> **không cần train** cho buổi báo cáo. Nếu bắt buộc phải train, giảm còn
> `epochs=10 imgsz=416` để có kết quả minh hoạ trong vài giờ.

---

## 8. Lỗi thường gặp

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `FileNotFoundError: best.pt` | Chạy sai thư mục | `cd` vào thư mục có `best.pt` (nhớ nó lồng 2 cấp) |
| `ModuleNotFoundError: ultralytics` | Chưa kích hoạt venv hoặc chưa cài | `.\.venv\Scripts\Activate.ps1` rồi `pip install -r requirements.txt` |
| `Activate.ps1 cannot be loaded` | PowerShell chặn script | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `torch` cài lỗi trên Python 3.13 | Bản torch chưa có wheel cho 3.13 | Cài thêm Python 3.11/3.12, tạo venv bằng bản đó: `py -3.11 -m venv .venv` |
| `cv2.error ... camera` / khung đen | Webcam bị app khác chiếm, hoặc chưa cấp quyền | Đóng Teams/Zoom/Camera; Settings → Privacy → Camera → bật cho Desktop apps |
| Streamlit báo cổng bận | 8501 đang dùng | `streamlit run app.py --server.port 8502` |
| Bấm bỏ tick "Bật Camera" mà vòng lặp không dừng | Vòng `while` trong `app.py` giữ nguyên giá trị `run_cam` lúc bắt đầu | Bấm **Stop** trên web (góc trên phải) hoặc `Ctrl+C` ở terminal |
| Nhãn hiện `P-102: C?m ?i ngu?c chi?u` | `cv2.putText` **không vẽ được dấu tiếng Việt** | Xem mục 9 |

---

## 9. Hai điểm nên biết trước khi bảo vệ

**a) Chữ tiếng Việt trong `app.py` bị lỗi dấu.**
OpenCV chỉ có font Hershey (ASCII), nên `cv2.putText` biến `Cấm đi ngược chiều` thành
`C?m ?i ngu?c chi?u`. Muốn hiện đúng, phải vẽ chữ bằng PIL với font Unicode (Arial/Segoe UI).
Cách sửa nhanh — thêm hàm này vào `app.py`:

```python
from PIL import Image, ImageDraw, ImageFont
FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)

def ve_chu(frame, label, x, y):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.text((x, max(y - 26, 0)), label, font=FONT,
           fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
```

rồi thay 3 dòng `cv2.getTextSize` / `cv2.rectangle` / `cv2.putText` bằng
`frame = ve_chu(frame, label, text_x, text_y)`.

**b) `app.py` chế độ webcam là vòng lặp vô hạn.**
Khối `while run_cam:` giữ nguyên giá trị `run_cam` tại thời điểm bắt đầu, nên bỏ tick trên
giao diện **không** làm dừng vòng lặp. Người dùng phải bấm **Stop** trên web hoặc `Ctrl+C`.
Nếu giảng viên thao tác thử, nên nói trước điều này để tránh tưởng app bị treo.

---

## 10. Kết quả mong đợi (để đối chiếu)

- `best.pt` load được, in ra 56 tên lớp.
- Đưa ảnh biển **P-102 (cấm đi ngược chiều)** → khung xoay bám sát viền biển, nhãn `P-102` + %.
- Ảnh trong `runs/obb/predict/` đã có khung vẽ sẵn → dùng làm minh chứng trong báo cáo.
