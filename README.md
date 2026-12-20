# Cuộc thi nội bộ AIO: Tìm vật thể theo câu mô tả (Visual Grounding)

[Mở notebook trên Google Colab](https://colab.research.google.com/github/AI-VIET-NAM-COMPANY/aio2026-competition-visual-grounding/blob/main/baseline_colab.ipynb)

## 1. Đề bài
Cho một ảnh và một câu mô tả tiếng Anh, ví dụ `dish in top right corner`, tìm **khung chữ nhật** bao quanh đúng vật thể mà câu nhắc tới.

- **Input:** ảnh `.jpg` và câu mô tả trong `test/cau_hoi.jsonl`.
- **Output:** file `predictions.txt`, mỗi dòng `<mã câu> <x1> <y1> <x2> <y2>` theo pixel của ảnh gốc, ví dụ `q48213 103.0 299.0 237.0 476.0`.
- **Điểm:** Acc@0.5, tỉ lệ câu có IoU từ 0,5 trở lên. Bằng điểm thì xét IoU trung bình, sau đó xét thời điểm nộp sớm hơn.

## 2. Dữ liệu
Dữ liệu lấy từ bộ RefCOCO, ảnh gốc thuộc bộ COCO. Các tập không có ảnh chung với nhau.

| Tập | Số vật thể | Số ảnh | Có đáp án | Dùng để |
|---|---|---|---|---|
| `train.jsonl` | 42.404 | 16.994 | có | huấn luyện |
| `val.jsonl` | 3.811 | 1.500 | có | tự đánh giá, chọn mô hình |
| `test/cau_hoi.jsonl` | 3.782 | 1.500 | không | chạy mô hình, nộp file dự đoán |

Một dòng của `train.jsonl`:

```json
{"image": "i37139.jpg", "width": 427, "height": 640, "bbox": [103, 299, 237, 476], "sentences": ["the lady with the blue shirt", "lady with back to us", "blue shirt"]}
```

`bbox` là khung đáp án `[x1, y1, x2, y2]` theo pixel của ảnh gốc, gốc tọa độ ở góc trên bên trái. `sentences` là các câu cùng mô tả một vật thể.

### Tải về
Các file dữ liệu nằm ở mục [Releases](../../releases/tag/v1) của repo này (bản `v1`). Notebook tải và giải nén sẵn tất cả.

| File | Dung lượng | Nội dung |
|---|---|---|
| `du-lieu-train-val-1.zip` | 1,6 GB | `train.jsonl`, `val.jsonl` và nửa đầu của `images/` |
| `du-lieu-train-val-2.zip` | 1,6 GB | nửa sau của `images/` |
| `bo-test.zip` | 0,2 GB | `test/cau_hoi.jsonl`, `test/images/`, không có đáp án |

Giải nén cả ba file vào cùng thư mục `data/`. Kiểm tra sau khi tải (SHA-256):

```
9850e151f9d33e774e3a3675ef4bd414defaa3be625edbc9ddb2a8d4bb901da5  du-lieu-train-val-1.zip
206d28a066d37a1153173721c911b3d613f5135b5da79c6043239e8999aaffa1  du-lieu-train-val-2.zip
e7ce26d2771a70744167ed35e64605d4fd8e74339e841526ff9ccc1258062bc5  bo-test.zip
```

## 3. Bắt đầu
Mở [`baseline_colab.ipynb`](https://colab.research.google.com/github/AI-VIET-NAM-COMPANY/aio2026-competition-visual-grounding/blob/main/baseline_colab.ipynb) trên Google Colab (GPU T4) rồi chạy lần lượt từng ô. Hoặc chạy tay:

```bash
pip install -r requirements.txt
python train.py --data data --out runs/swin_t
python predict.py --data_dir data/test --weights runs/swin_t/model.pt --output predictions.txt
```

Colab bị ngắt thì chạy lại notebook **từ ô đầu tiên**, giữ nguyên lệnh train; chương trình học tiếp từ `last.pt`. Vì vậy `--out` phải nằm trên Google Drive.

Mỗi lần đổi cấu hình thì đổi thư mục `--out`. Giữ thư mục cũ thì chương trình không học lại, chỉ in điểm cũ.

| File | Nội dung |
|---|---|
| `baseline_colab.ipynb` | Tải dữ liệu, xem thử, huấn luyện và tạo file nộp trên Colab |
| `dataset.py` | Đọc ảnh, câu và khung |
| `models.py` | Mô hình mẫu: ghép token ảnh và token câu vào một transformer |
| `train.py` | Huấn luyện |
| `predict.py` | Chạy mô hình trên bộ test, ghi `predictions.txt` |

Mô hình mẫu `swin_t` huấn luyện 10 epoch đạt Acc@0.5 public 44,86%. Kết quả mỗi lần huấn luyện có thể lệch một chút.

## 4. Luật về mô hình
1. Được dùng trọng số huấn luyện sẵn công khai, ví dụ ImageNet, BERT, CLIP.
2. Không dùng mô hình đã học sẵn việc tìm vật thể theo câu mô tả, kể cả để tạo nhãn huấn luyện. Ví dụ không được dùng: Florence-2, Grounding DINO, MDETR, Kosmos-2, Qwen-VL và mọi mô hình công khai đã học RefCOCO, RefCOCO+ hay RefCOCOg.
3. Không vẽ khung bằng tay, không tra cứu đáp án của bộ test dưới bất kỳ hình thức nào.
4. Các đội đứng đầu bảng cuối phải gửi code huấn luyện, `predict.py` và trọng số để ban tổ chức chạy lại và kiểm tra.

## 5. Nộp bài
Nộp `predictions.txt` ở trang cuộc thi trên LMS (mục Benchmark). Không nộp code.

- Đúng 3.782 dòng, mỗi mã câu trong bộ test xuất hiện đúng một lần.
- Tọa độ theo pixel của ảnh gốc, không phải số từ 0 đến 1. Mỗi khung phải có `x1 < x2` và `y1 < y2`.
- File sai định dạng bị từ chối ngay, kèm lý do, và không tính lượt.

Mốc thời gian, số lượt nộp mỗi ngày và luật thi ghi ở trang cuộc thi trên LMS.
