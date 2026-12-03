# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (khởi tạo từ trọng số COCO pretrained, giữ lại 3 kênh đầu ra `car`, `truck`, `person` ánh xạ sang `pedestrian`; huấn luyện cố định qua tất cả các vòng với `epochs = 50`, `imgsz = 640`, `batch = 8`, `freeze = 23`, `optimizer = AdamW`, `lr0 = 0.001`, `seed = 19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): Bộ test cố định gồm 30 ảnh thuộc 3 đoạn ghi (`R04`, `R05`, `R06`; mỗi đoạn 10 ảnh), mã SHA-256 của `labels/test.xml` là `441b10c4061736978329647a0e93dab42df85994587d096c80692ce46bdddb2f`. Tổng cộng có 105 box hợp lệ (1 ảnh không có đối tượng đạt tiêu chí là `d19_267.jpg`), phân bố:
  - `car`: 88 box (83,8%)
  - `truck`: 7 box (6,7%)
  - `pedestrian`: 10 box (9,5%)
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng lệnh `python3 tools/al.py init --seed 42` để chọn ngẫu nhiên phân tầng từ 258 ảnh trong `data/pool/images/`. Cách chọn này rải đều trên cả 7 đoạn ghi của pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`: mỗi đoạn 3 ảnh; `R10`: 2 ảnh), đảm bảo hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây để giảm trùng lặp cảnh tĩnh, đồng thời giữ tính tái lập qua `seed = 42`. Tập vòng 0 gồm 20 ảnh với 49 box (`car`: 35, `truck`: 8, `pedestrian`: 6; có 3 ảnh 0 box: `d19_039.jpg`, `d19_155.jpg`, `d19_278.jpg`).
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng thống nhất theo [hướng dẫn gán nhãn](docs/GUIDELINE.md) (ngưỡng chiều cao tối thiểu 16 px trên ảnh 480 × 300, không gán xe đạp có người đang ngồi trên yên như trong `d19_253.jpg`, không gán vật ngoài 3 lớp như cụm thùng rác trong `d19_267.jpg`). Đối với xe pickup lắp khung lồng sắt chở đồ cao hơn cabin (gặp ở `d19_007.jpg`, `d19_047.jpg`, `d19_051.jpg`, `d19_075.jpg`, `d19_228.jpg`), quy ước gán nhất quán là `truck` theo tiêu chí thùng chuyên dụng cao hơn cabin.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Các chỉ số Precision, Recall, F1 tính tại ngưỡng độ tin cậy 0,25.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.618 | 0.792 | 0.724 | 0.756 | 0.782 | 0.262 | 0.810 |
| round0 | 20 | 0.533 | 0.832 | 0.752 | 0.790 | 0.833 | 0.344 | 0.423 |
| round1 | 35 | 0.690 | 0.856 | 0.790 | 0.822 | 0.858 | 0.476 | 0.736 |
| round2 | 50 | 0.667 | 0.827 | 0.771 | 0.798 | 0.878 | 0.350 | 0.774 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 59 / 5 / 3 / 9 / 5 | `d19_075.jpg` (điểm bất định `0.9338`, 10 box ở ngưỡng `0.05`): cảnh ngã tư có nhiều xe chồng lấn trong bóng râm (xe pickup trắng ở mép trái, xe có khung lồng sắt chở hàng và xe tải hộp ở xa). Model phân vân giữa `car` và `truck`, dẫn đến gán nhầm pickup trắng thành `truck` (đã đổi lớp thành `car`) và vẽ box xe tải phía sau trùm sang xe phía trước (đã chỉnh tọa độ). |
| round2 | 15 / 15 | 36 / 1 / 0 / 8 / 4 | `d19_210.jpg` (điểm bất định `0.7461`, 5 box ở ngưỡng `0.05`): ảnh bị ngược sáng mạnh kèm bóng râm đậm phía bên trái làm hai xe con ở xa bị hòa lẫn tương phản. Model gộp hai xe này thành một box kéo dài (đã xóa 1 box gộp và thêm 2 box `car` riêng biệt). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: So với `baseline` (`mAP50 = 0.618`; `car = 0.782`, `truck = 0.262`, `pedestrian = 0.810`), `round0` giảm xuống `0.533` chủ yếu vì `pedestrian` tụt mạnh (`0.423`), dù `car` (`0.833`) và `truck` (`0.344`) đều tăng. `round1` đạt đỉnh `0.690` , còn model cuối `round2` (`models/final.pt`) đạt `0.667`: `car` tăng lên `0.878` (`+0.096`), `truck` lên `0.350` (`+0.088`), riêng `pedestrian` còn `0.774`.
- **Lớp cải thiện nhiều nhất, lớp kém nhất và vì sao**:
  - **Tốt nhất**: `car` tăng đều qua cả 3 vòng (`0.782 → 0.833 → 0.858 → 0.878`, `FN` giảm từ `23` xuống `15`) nhờ chiếm `136 / 170` box train tích lũy (`80,0%`) và `88 / 105` box test.
  - **Kém nhất**: `truck` có AP50 tuyệt đối thấp nhất (`0.350`) do mẫu rất ít (`20` box train, `0` box mới ở vòng 2; `7` box test) và dễ nhầm với `car`; còn `pedestrian` là lớp duy nhất ở `round2` thấp hơn baseline (`0.774` vs `0.810`) do baseline COCO đã mạnh sẵn trên `person`, trong khi vòng 0 chỉ có `6` box `pedestrian` (kèm 1 box nhiễu ở `d19_249.jpg`) gây `6` FP ở `round0` trước khi giảm dần về `2` FP ở `round2`.
- **Lỗi theo ID ảnh** (xét `results/round2/test_predictions.csv` ở ngưỡng `0.25`):
  - **Bỏ sót (FN)**: `d19_042.jpg` (`pedestrian` `[369, 134, 382, 165]`, cao `31 px`) không có dự đoán `pedestrian`. *Giả thuyết*: người mảnh (`13 px`), đứng trong bóng cây tối sát biển báo STOP nên độ tương phản thấp.
  - **Nhận nhầm (FP)**: `d19_267.jpg` (ảnh 0 box) dự đoán nhầm `truck` tại `[383.6, 151.3, 452.4, 210.1]` (`conf = 0.4040`). *Giả thuyết*: dãy thùng rác lớn tối màu cạnh hàng rào có hình khối chữ nhật giống thân xe tải, cộng với tập train thiếu mẫu `truck` (`20` box).
- **Ảnh model chọn khác gì so với ảnh vòng 0**: Vòng 0 rải đều 7 đoạn ghi, mật độ thấp (`2.45` box/ảnh, có `3/20` ảnh trống). Ngược lại, ảnh model chọn ở vòng 1–2 tập trung vào cảnh đông, khó (nhiều ở `R07`, `R03`, `R08`), đạt `5.07` box/ảnh ở vòng 1 (`12` box `truck`, `0` ảnh trống) với các ca chồng lấn, ngược sáng và xe nhỏ (`d19_075.jpg`, `d19_210.jpg`), kèm `2` ảnh 0 box ở vòng 2 (`d19_048.jpg`, `d19_069.jpg`) để kiểm tra nguy cơ bỏ sót hoàn toàn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Số mẫu của các lớp thiểu số quá nhỏ (`truck`: `7` box, `pedestrian`: `10` box so với `88` box `car`), khiến mỗi thay đổi nhỏ ở 1–2 dự đoán làm AP50 lớp đó và `mAP50` (trung bình đều 3 lớp) dao động mạnh (ví dụ ở `round2`, `tp` của `truck` vẫn là `3/7` như `round1`, nhưng `fp` tăng từ `2` lên `3` đã góp phần làm `AP50 truck` giảm từ `0.476` xuống `0.350`).
  - Ba đoạn ghi (`R04`, `R05`, `R06`) không đại diện cho mọi điều kiện giao thông; ngoài ra trong `d19_084.jpg` của bộ test có 2 xe buýt được gán nhãn `car`, tạo thêm độ nhạy nhất định khi đánh giá `FN` của lớp `car`. Do đó, chênh lệch `0.023` giữa `round1` (`0.690`) và `round2` (`0.667`) chưa đủ cơ sở để kết luận model vòng 2 tổng quát kém hơn vòng 1.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Vòng dừng và lý do**: Dừng sau vòng 2 (`round2`, 50 ảnh train; giữ nguyên `selections/round3.txt` và `prelabels/round3.xml` đã tạo và chép `results/round2/model.pt` sang `models/final.pt`). Lý do là hai vòng active learning bắt buộc đã hoàn tất, điểm bất định của các ảnh chọn cho vòng 3 tiếp tục giảm (trung bình `0.4485`, dải `0.2848–0.5905`), trong khi ở vòng 2 không thu thêm được box `truck` nào và `mAP50` dao động quanh `0.67–0.69`.
  - **Nếu có thêm hai giờ**: (1) gán nhãn 15 ảnh trong `selections/round3.txt` và chạy huấn luyện vòng 3 (65 ảnh) để kiểm chứng thêm xu hướng hội tụ; (2) rà soát lại tính nhất quán nhãn theo `docs/GUIDELINE.md` trên toàn bộ tập train (đặc biệt các box `pedestrian` và `truck` như ở `d19_249.jpg`) để giảm nhiễu khi cập nhật đầu phát hiện; (3) thiết kế tập validation nội bộ từ pool (thay vì `val = False`) và ưu tiên bổ sung mẫu các lớp thiểu số (`truck`, `pedestrian`) để khắc phục mất cân bằng lớp.
