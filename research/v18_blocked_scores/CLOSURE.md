# Kết quả Tri-SACTA V18

V18 bổ sung điểm tiện ích theo khối. Điểm kết hợp phần dư từ nhóm có đủ
hai tín hiệu với thông tin biên từ hai nhóm log rời để siết miền phân
phối chung. Hệ số học trên tập pilot riêng. Định lý trong bản thảo chứng
minh bảo đảm đồng thời theo thời gian dưới giả thiết trung bình có điều
kiện và miền giá trị đã biết.

## So sánh đã khóa

108 quỹ đạo dùng chung dữ liệu quan sát và ngân sách sai số 5%. Mốc
cuối có 1.024 khối và 32 nhóm pilot. Tiêu chí thắng là giảm ít nhất 10%
độ rộng trung bình ở mốc cuối, so sánh được trên đủ 108 quỹ đạo và không
tăng số quyết định sai. [Giao thức và tiêu chí](PROTOCOL.md)

| Phương pháp | Độ rộng cuối | V18 giảm | Hẹp hơn / hòa / rộng hơn | Qua mốc 10% |
| --- | ---: | ---: | ---: | --- |
| Betting từng ô, V17 | 0,04335 | 11,58% | 45 / 33 / 30 | Có |
| Betting từng ô, giao các mốc | 0,04324 | 11,35% | 42 / 33 / 33 | Có |
| Betting điểm ghép trực tiếp, giao các mốc | 0,04257 | 9,95% | 39 / 63 / 6 | Chưa |
| Điểm theo khối, V18 | 0,03833 | | | |

Ở cả bốn mốc, mọi phương pháp đều chứa phân phối thật trên 108/108 quỹ
đạo và đều có 0 quyết định sai quan sát được. Tại mốc cuối, V18 phát
57 quyết định, gồm 36 giữ và 21 chuyển, còn 51 trường hợp chưa đủ bằng
chứng. Đối chứng từng ô có giao các mốc phát 56 quyết định.

Hai đối chứng từng ô hẹp hơn V18 ở hai mốc đầu. Cả ba đối chứng hẹp hơn
một chút ở mốc cuối trong tầng nồng độ Dirichlet 30. Các khoảng bootstrap
thăm dò 95% của ba mức giảm đều chứa ngưỡng 10%. Hai kết quả thắng dựa
trên trung bình quan sát được trong thiết kế đã khóa.
[Dữ liệu từng quỹ đạo](evidence/benchmark.json) · [Phân tích theo tầng](evidence/descriptive.json)

## Dữ liệu thực

Trên 20 video nguồn giữ lại từ CH-SIMS, chính sách thích nghi và cố định
tốt nhất có cùng tiện ích thực nghiệm ở cả hai mức chi phí. V18 tái dùng
đúng phần giữ lại này. Cả bốn phương pháp cùng độ rộng 0,49 ở chi phí
0,02 và 0,46 ở chi phí 0,08. Mọi kết quả suy luận trên quần thể đều
chưa đủ bằng chứng để ra quyết định.
[Kết quả ngoài mẫu V17](../v17_grouped_certificates/evidence/chsims.json) · [Phép chạy lại V18](evidence/chsims_replay.json)

## Bản thảo và tái lập

[PDF bản thảo ẩn danh](paper/manuscript.pdf) · [Gói LaTeX chỉnh sửa](paper/paper-source.zip) · [Mã LaTeX](paper/manuscript.tex)

Dùng môi trường Python của repo và chạy lệnh từ thư mục V18. Hai file
CH-SIMS dưới đây là bản đặc trưng và nhãn đã kiểm SHA-256 theo V17.
[Nguồn và hướng dẫn tải](../v17_grouped_certificates/CLOSURE.md)

```sh
export PYTHONPATH="../v17_grouped_certificates:../v16_acquisition_audit"
../../.venv/bin/python -m unittest -v test_blocked.py
../../.venv/bin/python benchmark.py --jobs 3 --output /tmp/tri-v18-benchmark-rebuild.json
../../.venv/bin/python replay_chsims.py \
  --features /tmp/tri-v17-chsims/unaligned_39.pkl \
  --metadata /tmp/tri-v17-chsims/label.csv \
  --v17-evidence ../v17_grouped_certificates/evidence/chsims.json \
  --output /tmp/tri-v18-chsims-rebuild.json
cmp evidence/benchmark.json /tmp/tri-v18-benchmark-rebuild.json
cmp evidence/chsims_replay.json /tmp/tri-v18-chsims-rebuild.json
```

Để dựng lại hình, dùng Python có NumPy và Matplotlib với lệnh
`python analyze.py --result evidence/benchmark.json --output /tmp/tri-v18-descriptive.json --figure /tmp/tri-v18-widths.pdf`.
[Hướng dẫn biên dịch bản thảo](paper/README.md)

V18 phù hợp để nhắm một tạp chí Q2 thiên về phương pháp. Kết quả trên
CH-SIMS giới hạn tuyên bố về lợi ích triển khai.
