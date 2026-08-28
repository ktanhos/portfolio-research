# Output — Tái tạo bài báo cáo mẫu

Thư mục này được sinh ra bởi `sample_report_pipeline.py` (đặt ở gốc repo).

## Cách chạy

```bash
pip install -r requirements.txt
python3 sample_report_pipeline.py
```

Cấu hình (danh sách cổ phiếu, benchmark, ngày, lãi suất phi rủi ro, hệ số
ngại rủi ro, số vốn giả định) nằm ở đầu file `sample_report_pipeline.py`,
có thể chỉnh trực tiếp ở đó.

## Tình trạng lần chạy gần nhất trong môi trường này

Lần chạy thử trong sandbox hiện tại **KHÔNG lấy được dữ liệu thật** vì
chính sách mạng ra ngoài (egress policy) của sandbox này chặn tất cả các
host mà thư viện `vnstock` cần gọi tới, gồm:

- `hq.vnstocks.com` (403 — policy denial)
- `kbbuddywts.kbsec.com.vn` (nguồn dữ liệu mặc định `source="kbs"`, 403)
- `trading.vietcap.com.vn` (nguồn thay thế `source="vci"`, 403)
- `assets.msn.com` (nguồn thay thế `source="msn"`, 403)

Đây là chặn ở tầng hạ tầng của phiên làm việc này, không phải lỗi trong
code của pipeline hay của `portfolio_engine_core.py`. Chi tiết lỗi đầy đủ
nằm ở `BLOCKED_OR_ERROR.md` trong thư mục này.

**Đã kiểm chứng phần logic tính toán độc lập với việc lấy dữ liệu**: toàn
bộ chuỗi hàm (`calculate_returns` → `calculate_asset_statistics` →
`optimize_portfolios` → `build_efficient_frontier` → các hàm bổ sung
trong `sample_report_extensions.py` → `benchmark_comparison`) đã được
chạy thử với dữ liệu giá ngẫu nhiên có cùng hình dạng (6 mã, ~900 phiên)
để xác nhận không có lỗi runtime/logic. Kết quả của lần kiểm thử đó
**không được lưu vào thư mục này** vì đó là dữ liệu giả, không phải kết
quả nghiên cứu.

## Khi có kết nối mạng tới vnstock

Chạy lại đúng lệnh ở trên (trên máy có quyền truy cập ra ngoài tới các
host trên, hoặc trên Streamlit Cloud nơi repo này được thiết kế để chạy).
Pipeline sẽ tự tạo trong thư mục này:

- `tables/*.csv` — toàn bộ Bảng 5-18 của bài báo cáo mẫu.
- `charts/*.png` — toàn bộ Biểu đồ 1-12 của bài báo cáo mẫu.
- `assumptions.json` — ghi lại chính xác cấu hình và khoảng ngày thực tế
  đã dùng cho lần chạy đó (ngày đầu/cuối dữ liệu thật lấy được, điểm chia
  giai đoạn 1/2 theo dữ liệu thực tế, không phải giá trị cố định).
