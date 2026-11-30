# Driver Monitoring System (DMS) on ESP32-CAM — Convex Channel Pruning

Hệ thống giám sát trạng thái buồn ngủ của tài xế theo thời gian thực (**Awake / Sleepy**) triển khai trực tiếp trên **ESP32-CAM (AI-Thinker)** sử dụng **ESP-IDF + TensorFlow Lite Micro (`esp-tflite-micro`)**, đi kèm **Dashboard Python (Streamlit)** hỗ trợ Live Demo và A/B Hardware Benchmark giữa mô hình **Baseline Int8 CNN** và **Convex L1 Pruned Int8 CNN**.

---

## Architecture (2 Stages)

1. **Stage 1 — Eye Tracking & ROI Extraction (`dashboard/`):**
   - Hỗ trợ 3 nguồn đầu vào: Video demo (`.mp4`/`.avi`/`.mov`), Camera ngoài / DroidCam / IP Webcam, và camera OV2640 trực tiếp trên ESP32-CAM.
   - Bám khuôn mặt & viền mắt bằng **MediaPipe Face Mesh** (`FaceLandmarker` / `FaceMesh`, tự động fallback về OpenCV Haar Cascade), lọc mượt EMA (`α = 0.5`), hỗ trợ xoay khung hình (`0°`/`90°`/`180°`), lật ngang và cắt ô vuông `48×48` grayscale đồng tâm quanh 1 bên mắt (loại bỏ vùng lông mày).
   - Giao tiếp nhị phân tốc độ cao với ESP32-CAM qua UART (`460800` baud, khung `[0xAA, 0x55, CMD, LEN_L, LEN_H, PAYLOAD]` → phản hồi JSON `@DMS:{...}`).

2. **Stage 2 — Embedded TFLite Micro Inference (`main/`):**
   - Nén mạng CNN bằng **Convex Channel Pruning (Non-negative L1 Lasso)** và lượng tử hóa **Full Int8**.
   - Firmware C++ chạy ở `240 MHz` (`-O2`), tích hợp cả 2 mô hình (`model_baseline_data.h` & `model_pruned_data.h`) để chuyển nóng qua UART (`CMD 0x01`) và đo trực tiếp thời gian suy luận (`µs`) + dung lượng Tensor Arena RAM trên phần cứng thật.

---

## Hardware A/B Benchmark Results (ESP32-CAM)

Đánh giá trên **100 ảnh MRL Eye** (phân tầng **37 đối tượng** khác nhau, `seed=42`) trên phần cứng thật ESP32-CAM:

| Metric | Baseline Int8 CNN | Pruned Int8 CNN (Convex L1) | Improvement |
|---|---:|---:|---:|
| **Model Flash Size** | `249.10 KB` | `14.79 KB` | **16.84× smaller** |
| **Tensor Arena RAM** | `94.39 KB` | `33.11 KB` | **-64.9%** |
| **Inference Latency** | `2670.03 ms` | `243.63 ms` | **10.96× faster** |
| **Throughput** | `0.37 FPS` | `4.10 FPS` | **10.96× higher** |
| **Hardware Accuracy / Macro F1** | Preserved | `95.00%` / `94.99%` | Không suy giảm |

---

## Training Notebook & Artifacts

- **Kaggle Notebook (Training, Convex L1 Pruning & Int8 Quantization):** [final-c-2 (Kaggle)](https://www.kaggle.com/code/quanglam19082004/final-c-2) (exported locally as `dms_convex_pruning_esp32cam.ipynb`)
- **Report & Experiment Outputs:** `Báo cáo chuyền đề 2.pdf` và thư mục `output/` (chứa biểu đồ/CSV từ A/B Hardware Benchmark và ảnh chụp kết quả Live Demo).

---

## Repository Structure

```text
esp32cam_dms_pruning/
├── CMakeLists.txt
├── sdkconfig.defaults                # ESP32 240 MHz, -O2, PSRAM 80 MHz, large app partition
├── dependencies.lock
├── make_stratified_test.py           # Script trích tập test MRL Eye phân tầng theo đối tượng
├── dms_convex_pruning_esp32cam.ipynb # Kaggle training & Convex Channel Pruning notebook
├── Báo cáo chuyền đề 2.pdf           # Báo cáo dự án
├── main/                             # ESP-IDF C++ firmware & TFLite Micro models
│   ├── CMakeLists.txt
│   ├── idf_component.yml             # esp-tflite-micro & esp32-camera
│   ├── main.cpp
│   ├── tflm_engine.cpp/.h
│   ├── camera_driver.cpp/.h
│   ├── uart_protocol.cpp/.h
│   ├── model_baseline_data.h
│   └── model_pruned_data.h
├── dashboard/                        # Streamlit dashboard & UART host client
│   ├── app.py
│   ├── serial_client.py
│   ├── requirements.txt
│   └── models/face_landmarker.task
└── output/                           # Benchmark CSV/PNG & Live Demo screenshots
```

---

## Quick Start

### 1. Build & Flash Firmware (ESP-IDF)

```powershell
idf.py fullclean
idf.py build
idf.py -p COM3 flash
```

### 2. Run Streamlit Dashboard

```powershell
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```
