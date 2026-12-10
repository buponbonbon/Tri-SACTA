# Tri-SACTA V17 · Hồ sơ khép nghiên cứu

**V17 khép ở phạm vi phương pháp, chứng minh và thí nghiệm tái lập.**
Đóng góp là chứng nhận quyết định thu nhận thích ứng từ nhật ký tách
kênh và các nhóm ghép bổ sung, với sai số được kiểm soát đồng thời theo
các tiền tố quan sát. Kết quả trên CH-SIMS cho thấy giới hạn thực
tế của bằng chứng khi số video độc lập ít. [Phát biểu và chứng minh](METHOD.md)

## Điều được bảo chứng

Với một lớp chính sách và cách phân bổ sai số cố định trước khi đánh
giá, giả sử histogram theo nhóm của mỗi luồng có kỳ vọng có điều kiện
đúng như bảng biên hoặc bảng đồng thời mục tiêu. Khi đó tập luật khả
dĩ chứa luật thật đồng thời theo mọi tiền tố với xác suất ít nhất
95% ở mức đã dùng. Trên sự kiện này, cận trên chứng nhận khi giữ lịch
cố định. Cận bảo đảm của **một lịch cụ thể** chứng nhận khi chuyển,
và bộ giải được phép trả về chưa quyết định. Các phép cắt được sinh
theo nghiệm LP của phương án vector vẫn bao ngoài miền e-process.
Khi chọn giữa nhiều phương án sau khi xem dữ liệu, cần thêm cơ chế
phân bổ sai số hoặc một đánh giá giữ riêng mới. [Phạm vi bảo chứng](METHOD.md)

## Sổ thắng, hòa và thua

Thước đo chính là độ rộng trung bình khoảng gain ở mốc cuối, cùng
ngân sách sai số 5% và cùng dữ liệu từng lượt. Một kết quả thắng cần
giảm ít nhất 10% độ rộng và không thêm quyết định sai. Mô phỏng chính
gồm 108 chuỗi với bốn mốc, có 2.048 nhóm cho mỗi luồng riêng và 512
nhóm ghép ở mốc cuối. [Giao thức đã khóa](PROTOCOL.md)

| Phương án V17 | Đối chứng | Độ rộng trung bình V17 / đối chứng | Kết quả |
| --- | --- | ---: | --- |
| Betting theo hướng utility | Hoeffding theo nhóm, chia alpha theo mốc | 0,05942 / 0,19354 | **Thắng 69,30%**, hẹp hơn 108/108 |
| Betting theo hướng utility | Stitched Hoeffding theo nhóm | 0,05942 / 0,15555 | **Thắng 61,80%**, hẹp hơn 108/108 |
| Betting theo hướng utility | Empirical Bernstein theo nhóm | 0,05942 / 0,16253 | **Thắng 63,44%**, hẹp hơn 108/108 |
| Betting theo hướng utility | Betting theo từng ô | 0,05942 / 0,05915 | Rộng hơn **0,44%**, hẹp/hòa/rộng hơn 9/20/79 |
| Vùng vector và các phép cắt | Betting theo từng ô, 72 chuỗi mới | 0,06912 / 0,05735 | Rộng hơn **20,53%**, hẹp/hòa/rộng hơn 22/11/39 |

Ở mô phỏng chính, năm cách theo nhóm đều phủ luật thật ở các mốc
được kiểm tra trong 108/108 chuỗi và có 0 quyết định sai. Cả hai
cách betting đưa ra 36 quyết định ở mốc cuối, gồm 24 giữ lịch và
12 chuyển. Ba đối chứng theo nhóm còn lại đều trả về chưa quyết
định. Cách ghép mọi dòng như mẫu i.i.d. là kiểm soát âm. Nó chỉ phủ
đủ bốn mốc trong **44/108** chuỗi, có 1 quyết định sai và 6 miền rỗng
ở mốc cuối. Hậu kiểm vector ghi nhận 23 quyết định ở mốc cuối so
với 29 của betting theo ô. [Mô phỏng chính](evidence/simulation.json) · [Hậu kiểm vector](evidence/vector.json)

Với dữ liệu hiện có, **betting theo từng ô là cấu hình thực nghiệm
mạnh nhất**. Các phép cắt vector là một cấu hình có chứng minh
riêng, với nhược điểm về độ rộng được ghi trong bảng.

## Kiểm định cảm xúc ngoài miền

CH-SIMS được chia lại thành **40 video huấn luyện và 20 video giữ
riêng**, với 543 đoạn có cực tính trên tập giữ riêng và 0 video
trùng. Cả 60 video xuất hiện ở hơn một split chính thức. Kiểm
tra chỉ xác lập cách ly theo video nguồn. Mỗi video có trọng số
như nhau trong phép đo. Định danh dòng và nhãn của tệp đặc trưng
khớp với metadata. SHA-256 của tệp đặc trưng khớp bản MMSA.
[Bài báo CH-SIMS](https://aclanthology.org/2020.acl-main.343/) · [Đặc trưng và checksum MMSA](https://github.com/thuiar/MMSA#datasets)

| Đối chứng phân loại | Accuracy theo video | So với lịch dừng |
| --- | ---: | ---: |
| Dừng, nhãn đa số học trên train | 67,70% | Mốc |
| Chỉ âm thanh | 63,72% | −3,98 điểm % |
| Chỉ hình ảnh | **72,16%** | **+4,46 điểm %** |
| Hai tín hiệu rời rạc | **72,16%** | Hòa chỉ hình ảnh |
| Logistic nối đặc trưng âm thanh và hình ảnh | 68,79% | +1,09 điểm % |

Hình ảnh hơn logistic nối đặc trưng 3,37 điểm %, với khoảng
bootstrap thăm dò theo 20 video từ 0,94 đến 6,29 điểm %. Trong
lớp lịch đã khóa, tối ưu thích ứng và tối ưu cố định **hòa** trên
bảng ghép đầy đủ ở cả hai phí 0,02 và 0,08. Ở phí 0,02, giữ
riêng các bảng biên thực nghiệm cho khoảng gain [0, 0,0320] trong
khi gain ghép quan sát được là 0. Với chỉ tám video mỗi luồng
riêng và bốn video ghép, mọi phương án theo nhóm đều **chưa đưa
ra quyết định ở cấp quần thể** tại ngưỡng utility 0,01. Đây là
giới hạn mẫu thực nghiệm quan trọng nhất của V17.
[Kết quả CH-SIMS](evidence/chsims.json)

Kết quả V16 được dẫn riêng trong bài. Bộ giải giảm **77,8%** tổng
thời gian trên 117 trạng thái cùng đầu vào. Hai thử nghiệm giảm
số cặp của V16 đều thua đối chứng mạnh nhất. [Hồ sơ V16](../v16_acquisition_audit/CLOSURE.md)

Chạy lại cho kết quả JSON trùng từng byte ở cả ba thực nghiệm.
Bộ kiểm thử gồm 8 ca V17 và 19 ca hồi quy V16. Checksum V16
được xác minh trước và sau khi hoàn tất. Hướng dẫn và nguồn dữ
liệu được ghi trong README. [Chạy lại](README.md)

## Quyết định Q2 hay Q1

**Chọn Q2 làm đích chính cho bản thảo phương pháp.** Hồ sơ hiện
có chứng minh, thí nghiệm ở mức cùng sai số, đối chứng mạnh, và
một kiểm định cảm xúc ngoài miền. Nội dung này đủ để dựng một
bản thảo Q2 có luận điểm rõ. Trọng tâm phù hợp là bảo chứng ngưỡng
và giới hạn suy luận khi nhật ký nhóm thiếu ghép. Bản thảo cần
trình bày đầy đủ kết quả âm tính và phân biệt thắng về độ rộng
khoảng với thắng về hiệu quả chính sách.

**Chưa khuyên đi thẳng Q1.** Hiện chưa có chứng nhận quần thể
trên dữ liệu cảm xúc và chưa có cải thiện trước baseline betting
mạnh nhất. Để nâng mức thuyết phục, giá trị cao nhất đến từ một
kiểm định quy mô nhóm đủ lớn, có quyết định ngoài miền được
chứng nhận và đối chiếu trực tiếp với các cách betting cạnh tranh.

Nếu vẫn nhắm *Multimedia Tools and Applications*, Springer xác
nhận thu nhận và phân tích dữ liệu đa phương thức thuộc phạm vi.
SCImago 2025 xếp MTAP **Q1 ở Media Technology** và **Q2 ở
Software, Computer Networks and Communications, Hardware and
Architecture**. Dùng đúng ngành và hệ xếp hạng mà đơn vị xét duyệt
áp dụng. [Phạm vi Springer](https://link.springer.com/journal/11042/aims-and-scope) · [SCImago 2025](https://www.scimagojr.com/journalsearch.php?q=25627&tip=sid)
