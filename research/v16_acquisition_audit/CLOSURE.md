# V16 · Khép bản thử nghiệm chứng nhận và app

V16 khép ở phạm vi định lý, bộ giải quyết định và app phát lại cảm biến.
Kết quả thực nghiệm ủng hộ cải tiến thời gian tính chứng nhận. Giả thuyết
rằng thứ tự ghép theo ngưỡng cần ít cặp hơn đối chứng mạnh nhất vẫn mở.

## Kết quả đã xác minh

| Đánh giá | Kết quả |
| --- | --- |
| Thời gian tính chứng nhận, 117 đầu vào giống nhau | Tổng thời gian từ 2.656 ms xuống 590 ms, giảm **77,8%**. Trung vị từ 22,35 ms xuống 1,47 ms, P95 từ 25,22 ms xuống 23,66 ms. Ba cận, tính khả thi của lịch trộn và các quyết định đã được đối chiếu. |
| Kiểm tra app trong Chromium | Tái hiện các trạng thái giữ lịch, chuyển lịch và hết ngân sách. Ca MHEALTH thực hiện quyết định chuyển sau 6 cặp, trùng đầu ra dòng lệnh với cùng bộ giải. |
| Lượt dự đoán qua app | 30 yêu cầu HTTP nội bộ đạt trung vị 4,1 ms và P95 9,9 ms. Có các lượt đọc lần lượt 0, 1 và 2 kênh đúng theo lịch đã chọn. |
| Số cặp MHEALTH, 30 ca mỗi phương pháp | Theo ngưỡng dùng 31 cặp có phạt. Nghiệm cực trị dùng 25. Theo ngưỡng chứng nhận đủ 30 ca. Đối chiếu tất cả 120 lượt chạy xác nhận 117 quyết định, 3 ca hết ngân sách và 0 quyết định sai. |
| Số cặp DSA, 12 ca thử thách đủ điều kiện | Dự báo theo lô dùng 176 cặp có phạt. Nghiệm cực trị dùng 150. Dự báo theo lô chứng nhận đủ 12 ca. Trên toàn bộ 60 lượt thử, không phát hiện quyết định sai. |
| Số cặp lớn nhất, 24 ca tổng hợp duyệt hết | Quy hoạch minimax và các đối chứng có định hướng cùng dùng tổng 118 cặp trong trường hợp xấu nhất. Ngẫu nhiên có tổng 289 cặp. |
| Kiểm thử mã | 19 bài kiểm thử qua, bao gồm nhánh thu nhận hợp lệ, đối chiếu nghiệm LP, các hoàn tất nguyên trong ca nhỏ, và hai yêu cầu đồng thời không mở thừa cặp. |

[Chứng nhận](evidence/decision_speed.json) · [App](evidence/decision_app.json) ·
[MHEALTH](evidence/decision_mhealth.json) · [DSA](evidence/decision_dsa.json) ·
[Minimax](evidence/decision_minimax.json)

Bộ giải nhanh dùng nghiệm điểm khi miền hoàn tất chỉ có một phần tử.
Khi một lịch cố định tối ưu trên toàn miền, cận trên có công thức
theo hai đầu mút và bài toán đối ngẫu của một LP trả về hỗn hợp lịch
có bảo đảm. Các trường hợp còn lại dùng LP gốc. Lợi ích tốc độ tập trung
ở hai nhánh chuyên biệt. P95 vẫn thường gặp đường LP dự phòng.
[Giao thức thời gian](DECISION_SPEED_PROTOCOL.md)

Thực nghiệm app đo HTTP nội bộ và truy xuất dữ liệu cảm biến đã ghi.
Số liệu chi phí thu nhận trong app là chi phí quy ước. Triển khai
trên luồng cảm xúc thực và kiểm định ngoại suy theo người nói thuộc
giai đoạn V17. [Phương pháp](DECISION_METHOD.md)

## Chạy app

Từ thư mục gốc Tri-SACTA, dùng môi trường Python CPU đã thiết lập.
Lệnh sau chạy hai ca minh họa giữ/chuyển lịch và hai ca hữu hạn.

```bash
cd research/v16_acquisition_audit
../../.venv/bin/python -m unittest -v test_bounds test_decision
../../.venv/bin/python decision_app.py --host 0.0.0.0 --port 3100
```

Thêm `--har <thư-mục-cache>`, `--mhealth <tệp-zip-UCI>` hoặc
`--dsa <tệp-zip-UCI>` để chạy dữ liệu thật. Dùng
`--report evidence/decision_dsa.json` để hiện bảng đối chiếu. Trong app
có thể bắt đầu ca, ghép một cặp, chạy đến quyết định, chạy dự đoán một
dòng và tải JSON. [Ảnh app](evidence/decision_app.png)

Tái lập các phép đo từ cùng thư mục với đường dẫn tới dữ liệu đã tải.

```bash
../../.venv/bin/python decision_benchmark.py --dataset mhealth --cache /tmp/tri-sacta-mhealth.zip --output /tmp/mhealth-result.json
../../.venv/bin/python decision_benchmark.py --dataset dsa --cache /tmp/tri-sacta-dsa.zip --output /tmp/dsa-result.json
../../.venv/bin/python decision_minimax_benchmark.py --output /tmp/minimax-result.json
../../.venv/bin/python decision_speed_benchmark.py --har /tmp/tri-sacta-uci-har \
  --mhealth /tmp/tri-sacta-mhealth.zip --dsa /tmp/tri-sacta-dsa.zip --output /tmp/speed-result.json
```

Các bộ dữ liệu dùng trong phiên gồm [UCI HAR](https://doi.org/10.24432/C54S4K),
[MHEALTH](https://doi.org/10.24432/C5TW22) và
[Daily and Sports Activities](https://doi.org/10.24432/C5C59F).
