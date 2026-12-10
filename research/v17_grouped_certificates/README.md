# V17 · Chứng nhận với dữ liệu theo người tham gia

V17 xây dựng miền tin cậy theo nhóm và dùng bộ giải V16 để
chứng nhận giữ lịch cố định, chuyển sang lịch thích ứng hoặc
chờ thêm bằng chứng. [Hồ sơ khép, bảng đối chứng và đánh giá Q2/Q1](CLOSURE.md)

[Phương pháp](METHOD.md) · [Giao thức chính](PROTOCOL.md) ·
[Giao thức vector](VECTOR_PROTOCOL.md) ·
[Bản khóa V16](../v16_acquisition_audit/FREEZE.sha256)

Từ thư mục gốc Tri-SACTA, dùng môi trường Python CPU đã thiết
lập và các tệp CH-SIMS đã xác minh. Lệnh dưới đây xuất kết quả
ra thư mục tạm để giữ bằng chứng đã lưu.

```bash
cd research/v17_grouped_certificates
export PYTHONPATH=../v16_acquisition_audit
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
../../.venv/bin/python -m unittest -v test_group_panels test_stream_certificate
../../.venv/bin/python simulation.py --jobs 2 --output /tmp/v17-simulation.json
../../.venv/bin/python vector_study.py --jobs 2 --output /tmp/v17-vector.json
../../.venv/bin/python external_chsims.py \
  --features /tmp/tri-v17-chsims/unaligned_39.pkl \
  --metadata /tmp/tri-v17-chsims/label.csv --output /tmp/v17-chsims.json
```

Tệp đặc trưng mong đợi là `SIMS/Processed/unaligned_39.pkl` của
MMSA. Metadata và bản sao đặc trưng được đọc ở revision
`b1c55d5b49497ebf53a39eac6d14e35fafc26ebe`. Mã kiểm tra
SHA-256 chính thức của đặc trưng trước khi đọc.
[MMSA](https://github.com/thuiar/MMSA#datasets) ·
[Bản sao dữ liệu](https://huggingface.co/datasets/tamb2203579/CH-SIMS/tree/b1c55d5b49497ebf53a39eac6d14e35fafc26ebe)
