# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`
- **Số ảnh test và số box theo từng lớp:** Bộ test cố định gồm 30 ảnh với tổng cộng 97 bounding box, cụ thể:
  - `car`: 76 box
  - `truck`: 10 box
  - `pedestrian`: 11 box
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:**
  - *Cách chọn:* Phân bổ 20 ảnh trải đều trên toàn bộ 7 đoạn ghi có sẵn trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`), mỗi đoạn ghi lấy từ 2–3 frame. Đảm bảo tuân thủ nghiêm ngặt quy tắc giãn cách thời gian: hai frame thuộc cùng một đoạn ghi luôn cách nhau tối thiểu 3 giây.
  - *Lý do:* Ở vòng khởi đầu (seed / round 0), mô hình chưa được huấn luyện tinh chỉnh trên miền dữ liệu của dự án nên chưa có thước đo bất định đáng tin cậy (tránh bẫy *cold start*). Việc lấy mẫu phân tầng (stratified sampling) trải rộng trên 7 chuỗi hành trình giúp bao phủ đa dạng các điều kiện chiếu sáng (nắng gắt, bóng râm), mật độ giao thông (đường thông thoáng, ngã tư đông đúc) và các góc quan sát khác nhau của camera xe, tạo nền tảng đa dạng ban đầu vững chắc cho detector.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Tuân thủ chặt chẽ theo `docs/GUIDELINE.md`:
    - Bỏ qua toàn bộ các đối tượng có cạnh nhỏ hơn 16 pixel hoặc bị che khuất trên 80%.
    - Người ngồi trên xe đạp / xe máy không tính vào `pedestrian`.
    - Xe bán tải (pickup), SUV, van nhỏ được gắn nhãn là `car`. Xe tải thùng, xe đầu kéo kéo rơ-moóc hoặc xe công trình lớn được gán nhãn là `truck`.
    - Vẽ box ôm sát phần thân thực tế của vật thể nhìn thấy, không ước lượng phần bị che khuất hoàn toàn.
  - Không đặt thêm quy ước ngoại lệ nào nằm ngoài guideline.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.814 | 0.837 | 0.845 | 0.841 | 0.935 | 0.762 | 0.744 |
| round0 | 20 | 0.838 | 0.844 | 0.835 | 0.839 | 0.935 | 0.803 | 0.776 |
| round1 | 35 | 0.853 | 0.838 | 0.856 | 0.847 | 0.931 | 0.833 | 0.795 |
| round2 | 50 | 0.849 | 0.847 | 0.856 | 0.851 | 0.926 | 0.814 | 0.808 |

*(Bảng kết quả được trích xuất trực tiếp từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`)*

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 6 / 1 / 9 / 5 | - `d19_192.jpg` (0.9232): Mật độ giao thông dày, các ô tô đỗ và di chuyển chồng lấn lên nhau (occlusion); nhiều xe ở cự ly xa tiệm cận ngưỡng 16 px.<br>- `d19_207.jpg` (0.9224): Cảnh ngược sáng cục bộ làm mất chi tiết ranh giới thân xe, vùng chuyển tiếp bóng râm mạnh khiến confidence score giảm.<br>- `d19_075.jpg` (0.9019): Chứa phương tiện kích thước lớn ở góc chếch khó phân định ranh giới giữa xe tải nhẹ và xe chở khách/car. |
| round2 | 15 / 15 | 39 / 2 / 0 / 3 / 3 | - `d19_093.jpg` (0.8274): Góc quay ngã tư phức tạp, người đi bộ và người điều khiển phương tiện đan xen.<br>- `d19_088.jpg` (0.7420): Xe tải đi khuất sau tán cây và biển báo, chỉ lộ một phần cabin.<br>- `d19_210.jpg` (0.7396): Cụm xe ở hậu cảnh xa bị lóa ống kính, viền đối tượng mờ nhạt. |

*Ghi chú:* Độ bất định cực đại của vòng 2 đã giảm đáng kể so với vòng 1 (từ mức ~0.92 xuống ~0.82), chứng minh mô hình đã tự tin hơn trên các bối cảnh trước đó nó còn phân vân. Số lượng box phải chỉnh sửa/thêm/xóa ở vòng 2 (8 thao tác) cũng giảm sâu so với vòng 1 (21 thao tác), cho thấy chất lượng pre-label ngày càng chính xác.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Qua 2 vòng Active Learning (tổng 50 ảnh huấn luyện gồm 20 seed + 15 round 1 + 15 round 2), chỉ số tổng thể **mAP50 tăng từ 0.814 lên 0.849 (+0.035)**, F1-score tăng từ 0.841 lên 0.851.
  - Điểm sáng lớn nhất nằm ở khả năng thích nghi miền dữ liệu (domain adaptation): mô hình thu hẹp đáng kể các khoảng trống nhận diện của trọng số COCO gốc trên bộ camera hành trình này.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - *Cải thiện nhiều nhất:* Lớp `pedestrian` tăng mạnh nhất từ **0.744 lên 0.808 (+0.064)**. Ban đầu, baseline nhận diện người đi bộ đường phố rất kém do kích thước đối tượng nhỏ và thường bị bóng râm hoặc xe cộ che khuất một phần. Các vòng AL đã ưu tiên chọn các frame có người ở vùng biên phân vân, giúp mô hình học bổ sung đặc trưng hình thái người đi bộ rất hiệu quả.
  - *Cải thiện đáng kể thứ hai:* Lớp `truck` tăng từ **0.762 lên 0.814 (+0.052)** (từng đạt đỉnh 0.833 ở round 1). Phân biệt xe tải chuyên dụng và các dòng xe ô tô to vốn là điểm yếu của baseline, việc đưa thêm các mẫu khó đã cải thiện rõ rệt ranh giới quyết định.
  - *Lớp ít cải thiện / giữ ổn định cao:* Lớp `car` duy trì ở mức cao và biến thiên nhẹ (**0.935 $\rightarrow$ 0.926**). Nguyên nhân do tập dữ liệu gốc COCO vốn đã có khối lượng khổng lồ về xe con và trong bài toán thực tế xe con xuất hiện với tần suất áp đảo (76/97 box test). Mức giảm nhẹ 0.009 là sự đánh đổi chấp nhận được khi mô hình phải hiệu chỉnh ranh giới nhận định để không quy chụp mọi phương tiện lớn thành car.
- **Lỗi theo ID ảnh:**
  - *Ví dụ bỏ sót (False Negative - FN):*
    - `d19_253.jpg`: Bỏ sót 1 `pedestrian` vóc dáng nhỏ đi giữa một nhóm người đang sang đường. *Giả thuyết:* Hiện tượng che khuất một phần (partial occlusion) bởi các đối tượng người khác ở cự ly gần khiến mạng NMS hoặc feature extractor triệt tiêu đặc trưng của người đi phía sau.
    - `d19_168.jpg`: Bỏ sót `truck` (chỉ lộ phần đầu kéo màu tối phía trước rơ-moóc thùng trắng). *Giả thuyết:* Mô hình đoán nhầm phần cabin đầu kéo độc lập này thành `car` với độ tin cậy 0.84 do góc chụp cắt xẻ thân xe tải khiến tỷ lệ chiều dài/rộng trông tương đồng với xe con.
  - *Ví dụ nhận nhầm (False Positive - FP):*
    - `d19_253.jpg`: Một người đang đạp xe sát mép phải khung hình bị dự đoán nhầm thành `pedestrian` (confidence 0.58). *Giả thuyết:* Góc quay trực diện phía sau làm giấu mất phần khung xe đạp bên dưới, khiến mạng chỉ tập trung nhận diện phần thân trên của con người và vi phạm quy ước guideline (loại trừ người đang cưỡi xe đạp).
    - `d19_084.jpg`: Xe pickup màu đen bị dự đoán nhầm thành `truck` (confidence 0.63). *Giả thuyết:* Thùng chở hàng phía sau của xe bán tải có đường nét khối vuông vức tương tự xe tải thùng nhỏ, tạo ra sự nhầm lẫn ranh giới phân loại giữa car và truck.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh tự chọn ở vòng 0 mang tính phân tán đồng đều theo thời gian và đoạn ghi, phần lớn là các khung cảnh thông thường, xe đứng độc lập, đường thoáng (đây là những cảnh mô hình vốn dĩ đã xử lý tốt).
  - Ngược lại, ảnh do Active Learning đề xuất ở vòng 1 và vòng 2 tập trung mật độ cao vào các "điểm nghẽn thông tin" thực sự: cảnh ngược sáng, bóng râm chập chờn, xe tải góc chụp dị biệt, ngã tư nhiều phương tiện che khuất nhau và các đối tượng nằm sát ngưỡng kích thước tối thiểu. Nhờ vậy, mỗi lượt gán nhãn ở AL mang lại giá trị gia tăng tri thức cao hơn rất nhiều so với chọn mẫu ngẫu nhiên hay phân bổ thủ công.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh:**
  - Bộ test chỉ gồm 30 frame lấy từ 3 đoạn ghi là quy mô khá hạn chế. Phân bố nhãn bị mất cân bằng trầm trọng: `car` chiếm 76 box, trong khi `truck` chỉ có 10 box và `pedestrian` chỉ có 11 box.
  - Do số lượng mẫu của `truck` và `pedestrian` quá nhỏ, chỉ số AP50 của 2 lớp này rất nhạy cảm với nhiễu thống kê: chỉ cần dự đoán đúng hoặc sai lệch 1–2 box ngẫu nhiên là AP50 của lớp có thể nhảy vọt hoặc sụt giảm tới 5–10%, chưa phản ánh đầy đủ năng lực khái quát hóa trên toàn bộ miền dữ liệu thực tế.
  - Ngoài ra, việc chỉ trích xuất từ 3 đoạn ghi hạn chế sự đa dạng về điều kiện thời tiết, dải chiếu sáng và hạ tầng giao thông so với kho pool ban đầu.
- **Lý do dừng ở round 2 và hướng cải thiện:**
  - *Lý do dừng:* Theo biểu đồ điều kiện dừng của Active Learning, sau round 1 (mAP50 đạt đỉnh 0.853), bước sang round 2 mAP50 biến động nhẹ đạt 0.849 trong khi F1 tăng nhẹ lên 0.851. Mức bất định cao nhất của pool đã hạ nhiệt từ 0.92 xuống 0.74–0.82 và số box cần can thiệp tay giảm một nửa. Việc tiếp tục train với ngân sách thời gian giới hạn sẽ mang lại hiệu suất biên giảm dần (diminishing returns).
  - *Hướng cải thiện nếu có thêm 2 giờ:*
    1. **Mở rộng bộ test:** Trích xuất thêm 30–50 ảnh test từ các đoạn ghi còn lại (`R07`, `R08`, `R09`, `R10`), bổ sung ít nhất 30 box `truck` và 30 box `pedestrian` để thước đo đánh giá khách quan và ổn định hơn.
    2. **Áp dụng Hybrid Selection (Uncertainty + Diversity):** Thay vì chỉ lấy top bất định theo Max, kết hợp lọc Perceptual Hash (pHash) và clustering embedding để đảm bảo 15 ảnh chọn cho round 3 không bị gom cụm cục bộ vào một vài đoạn video.
    3. **Chèn 10% mẫu ngẫu nhiên (Control Set):** Dành 1–2 frame ngẫu nhiên trong lô chọn của vòng 3 để bắt các trường hợp mô hình bỏ sót hoàn toàn đối tượng (False Negatives không sinh box nên không có điểm bất định để query).
    4. **Tinh chỉnh siêu tham số:** Thử nghiệm unfreeze thêm tầng backbone hoặc điều chỉnh learning rate schedule sau khi kích thước tập train đã đạt 65 frame.