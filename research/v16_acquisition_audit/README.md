# Tri-SACTA V16 · Kiểm định giá trị của thu nhận thích ứng

[Hồ sơ khép V16, app và kết quả bộ giải quyết định](CLOSURE.md)

**Đánh giá nội bộ hiện tại là 8/10 cho đóng góp về định danh và thiết kế ghép nhật ký.** Đóng góp đề xuất là một phép
kiểm định xem nhật ký cảm biến ghi riêng lẻ đủ để kết luận gì về lợi ích
của thu nhận thích ứng. Phương pháp tính cận sắc cho lợi ích so với
lịch cố định, tính utility bảo đảm của một policy dùng chung, và xác
định chi phí ghép dữ liệu theo lớp nhỏ nhất đủ để biết mọi chênh lệch
utility trong tập policy. [Phát biểu và chứng minh](METHOD.md)

## Bằng chứng

| Kiểm tra | Kết quả |
| --- | --- |
| Phản ví dụ với cùng hai bảng biên | Gain tối ưu trải từ 0 đến 0,048. Utility bảo đảm của một policy so với lịch cố định tốt nhất theo từng luật là −0,0276. |
| UCI HAR, 2.947 cửa sổ từ 9 người giữ riêng | Gain tối ưu khi ghép toàn bộ nằm trong 0–0,00111 ở bốn mức phí. Cận trên khi chỉ có hai bảng biên lên đến 0,01089. |
| UCI HAR, ghép 147 dòng ở phí 0,03 | Độ rộng trung bình 0,01030 với ngẫu nhiên, 0,00179 với quy tắc dựa vào hai nghiệm cực trị, và xấp xỉ 0 với đối chứng Fréchet. |
| UCI HAR, thiết kế ghép theo lớp có bảo đảm | Ghép 104 trong 2.947 dòng đủ xác định mọi chênh lệch utility trong tập policy. Ghép 114 dòng là mức tối thiểu nếu mục tiêu là xác định toàn bộ bảng đồng thời theo cùng kiểu ghép. |
| MOSEI development, 9 cặp predictor/seed ở λ = 0,02 | Thiết kế có bảo đảm dùng tổng cộng 288 dòng theo từng cặp so với 345 cho toàn bộ bảng đồng thời, giảm 16,5%. Ở mức 25 dòng/cặp, độ rộng trung bình là 0,00667 với quy tắc dựa vào nghiệm cực trị, 0,00897 với Fréchet và 0,02049 với ngẫu nhiên. |
| So sánh trực tiếp P7 − P6 gốc ở 27 ngữ cảnh CLEAN | Chênh lệch utility −0,000029. Khoảng bootstrap 95% theo 46 video là [−0,002411, +0,002705] trên development cal. |

Trên UCI HAR ở phí 0,01, lịch nhìn trước học trên train hơn Greedy
0,00087 utility theo trung bình người tham gia, với khoảng bootstrap
thăm dò [−0,00147, +0,00479]. Lịch tối ưu theo cận bảo đảm đạt
chênh lệch +0,00431 với khoảng [−0,00016, +0,00909]. Chín người giữ riêng
cho phép kiểm tra khả năng chuyển sang miền cảm biến. Các khoảng bootstrap
cung cấp phân tích độ nhạy trên mẫu nhỏ. Cả bảy tệp sử dụng đã được
kiểm tra trùng dữ liệu nguồn chính thức sau khi đọc. SHA-256 của
gói nguồn là `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`.
[Nguồn UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [Kết quả UCI HAR](evidence/har.json)

Thử nghiệm MOSEI dùng bảng quyết định TAV rời rạc được chưng cất từ val,
có mức đồng thuận 75,6–93,6% với TAV gốc trên cal. Kết quả transfer đo
tập policy rời rạc và chi phí danh nghĩa. Phân tích P7 − P6 dùng
các shard gốc và được báo cáo riêng. [MOSEI](evidence/mosei_development.json) · [P7 − P6](evidence/v15_routers.json)

Các thiết kế ghép được mô phỏng trên những hàng gốc có thể đối chiếu.
Cận của thí nghiệm ghép dùng hai bảng biên chính xác của cùng một tập
mẫu. Phần mở rộng cho hai mẫu i.i.d. từ cùng phân phối dùng vùng tin
cậy đồng thời cho các ô của hai bảng biên. Trong 300 lượt mô phỏng,
vùng tin cậy chứa các bảng thật ở 292 lượt và khoảng gain chứa toàn bộ
khoảng mục tiêu ở 300 lượt. Độ rộng trung bình vẫn là 0,0787 ở 5.000
dòng mỗi bảng, so với 0,048 khi biết chính xác hai bảng biên. Dữ liệu
cảm biến theo cụm vẫn cần vùng tin cậy phù hợp với thiết kế lấy mẫu.
[Giao thức](PROTOCOL.md) · [Mô phỏng bảng biên](evidence/panel_uncertainty.json)

## Đối chiếu công trình gần

- Toàn văn ACO (§3.2–3.6) và SEFA (§2–5) mô tả các cách lập lịch bằng kỳ
  vọng có điều kiện và mô hình thay thế. Phép kiểm định ở đây lấy tập mọi
  phân phối đồng thời tương thích và định lượng giá trị của việc ghép
  nhật ký trước khi chọn cách ước lượng kỳ vọng. [ACO](https://proceedings.mlr.press/v235/valancius24a.html) · [SEFA](https://proceedings.mlr.press/v267/norcliffe25a.html)
- SemARC v2 §3.2 và Hệ quả 3.2 giả định có thể xấp xỉ phân phối
  trạng thái kế tiếp với sai số total variation được kiểm soát.
  Bộ điều khiển dùng các dự đoán cùng mẫu ở nhiều thứ tự thu
  nhận. Trong bài này, cận định danh cho biết các bảng biên có thể
  để lại bao nhiêu bất định về lợi ích của việc dùng trạng thái kế tiếp.
  [SemARC v2](https://arxiv.org/abs/2610.07466v2)
- Bingham v1 Định nghĩa 1 cho trước phân phối đồng thời. Định lý 20
  chặn chênh lệch giữa EIG-Cost và tối ưu ngân sách cứng bằng phần
  dư ngân sách và sai lệch của Greedy ở mục tiêu có phạt chi phí.
  Bài này xét utility từ predictor cố định và tối ưu trên các
  phân phối tương thích với những bảng biên được quan sát.
  [Lagrangian Structure v1](https://arxiv.org/abs/2610.21919v1)
- GUARD v1 Định lý 1 xác định phần sai số có thể hiệu chỉnh khi
  tập quan sát đã cố định. Mệnh đề 8 giữ nguyên luật của các
  quan sát đã ghép và thay đổi luật nhãn để chứng minh bài toán
  không định danh. Ở đây nhãn đã nằm trong hai bảng biên. Phản
  ví dụ thay đổi phân phối đồng thời của hai tín hiệu và tác
  động đến giá trị của quyết định thu nhận.
  [GUARD v1](https://arxiv.org/abs/2611.23886v1)
- Cận Fréchet và biên vận tải là công cụ đã có. Kallus và cộng
  sự §4–6 đã sử dụng tập phân phối tương thích để định danh từng
  phần thước đo công bằng. Các nghiên cứu statistical matching
  và ecological inference cũng đã lập cận hoặc tối ưu thiết kế
  lấy mẫu phụ. Phần khác biệt đề xuất là đại lượng giữa hai lớp
  lịch thu nhận tối ưu, bảo đảm cho một policy dùng chung và
  điều kiện chu trình xác định lớp tối thiểu cần ghép để nhận
  diện mọi chênh lệch utility.
  [Kallus và cộng sự](https://arxiv.org/abs/1906.00285) · [Statistical matching](https://doi.org/10.1016/j.csda.2016.06.005) · [Thiết kế mẫu phụ](https://doi.org/10.1111/j.1467-985x.2007.00511.x)
- Kho LIBRA mô tả lập kế hoạch Bellman khi cơ chế ghi nhận MNAR
  làm sai lệch việc ước lượng lợi ích. Bảo đảm ghép ở đây bắt đầu
  từ các bảng biên đại diện cho cùng tập đích. Các truy vấn
  arXiv và Crossref ngày 08/12/2026 dùng tổ hợp các từ khóa
  *active feature acquisition*, *partial identification*,
  *statistical matching* và *subsample design*. Việc đối chiếu gồm
  các bài gần nhất tìm được và còn phụ thuộc phạm vi tìm kiếm.
  [LIBRA](https://github.com/YifanWang-China/LIBRA/tree/a261b465935e848c05a22a3622ae1c58a477b8b0)

## Điểm nội bộ

| Tiêu chí | Điểm trên 2 | Bằng chứng |
| --- | ---: | --- |
| Câu hỏi khác biệt và kiểm chứng được | 2 | Giá trị thích ứng và chi phí ghép nhật ký là hai đại lượng cụ thể. |
| Phát biểu, chứng minh và kiểm thử | 2 | Cận đạt được, nghiệm tối ưu bảo đảm, phản ví dụ, thiết kế ghép tối thiểu và kiểm thử độc lập bằng liệt kê. |
| Kiểm tra thực nghiệm | 1,5 | Chuyển miền trên UCI HAR và tái phân tích MOSEI development. Mẫu độc lập nhỏ và dữ liệu ghép được mô phỏng. |
| Phân biệt với công trình gần | 1,5 | Đã đối chiếu giả định và định lý trong toàn văn ACO, SEFA, SemARC, Bingham, GUARD và Kallus. Xác định phần sử dụng lại từ statistical matching và phần mở rộng của phương pháp. |
| Khả năng áp dụng ngoài thiết lập thử | 1 | Có công thức cho hai tín hiệu rời rạc và mở rộng cho sai số bảng biên i.i.d. Cần xác minh với nhật ký vận hành thực và sai số theo cụm. |

Luận điểm phù hợp nhất cho bản thảo là định danh giá trị của thu nhận
thích ứng và chọn dữ liệu cần ghép. Điểm 8/10 áp dụng cho phạm vi lý thuyết
và thực nghiệm trên. Kiểm nghiệm nhật ký độc lập trong bài toán cảm xúc
và đánh giá của phản biện vẫn là các bước riêng trước khi chốt đích nộp.
Các kết quả utility của P7 vẫn gần 0 trong thiết lập đã kiểm tra.

## Chạy lại

Từ thư mục gốc Tri-SACTA, dùng môi trường Python đã thiết lập. Các tập
dữ liệu tải xuống được kiểm tra bằng hash và lưu trong thư mục tạm.
Các kết quả kiểm tra trong [evidence](evidence) giữ cả trường hợp
hòa và kết quả bất lợi.

```bash
cd research/v16_acquisition_audit
../../.venv/bin/python -m unittest -v test_bounds
../../.venv/bin/python har_experiment.py --cache /tmp/tri-sacta-uci-har --output /tmp/har.json
../../.venv/bin/python pair_audit.py --cache /tmp/tri-sacta-uci-har --output /tmp/har_pairing.json
../../.venv/bin/python mosei_experiment.py --cache /tmp/tri-sacta-v15-probabilities \
  --output /tmp/mosei_development.json --audit-output /tmp/mosei_pairing.json
../../.venv/bin/python v15_router_diagnostic.py --output /tmp/v15_routers.json
../../.venv/bin/python panel_uncertainty.py --output /tmp/panel_uncertainty.json
```
