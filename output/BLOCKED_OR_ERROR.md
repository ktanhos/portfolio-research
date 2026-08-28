# Pipeline dừng do lỗi lấy dữ liệu hoặc lỗi thực thi

Lỗi: Không lấy được dữ liệu giá cho các mã cổ phiếu đã cấu hình. Xem output/BLOCKED_OR_ERROR.md để biết chi tiết.

```
Traceback (most recent call last):
  File "/home/user/portfolio-research/sample_report_pipeline.py", line 434, in <module>
    main()
  File "/home/user/portfolio-research/sample_report_pipeline.py", line 117, in main
    raise RuntimeError(
RuntimeError: Không lấy được dữ liệu giá cho các mã cổ phiếu đã cấu hình. Xem output/BLOCKED_OR_ERROR.md để biết chi tiết.
```
