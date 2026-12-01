# Thẻ mô hình (Model card) – Bộ giám sát PCA (T² + SPE), Đề tài 8, Nhóm 06

Theo khung *Model Cards for Model Reporting* (Mitchell et al., 2019). Bản đầy đủ: Phụ lục B của báo cáo.

## Chi tiết mô hình
- `StandardScaler` (ước lượng từ dữ liệu huấn luyện) + `lowrank.PCASVD` (Phần A), k theo quy tắc 90 % phương sai
  + `lowrank.PCAMonitor`; thống kê kết hợp max(T²/UCL_T², SPE/UCL_SPE).
- Ngưỡng: phân vị 99 % của điểm số trên các phiên bình thường của tập kiểm định (báo động giả mục tiêu 1 % mỗi cửa sổ).
- Cảnh báo khi ≥ 3 trong 5 cửa sổ liên tiếp vượt ngưỡng.
- Đặc trưng chính: dải tần (96 chiều). Phương án bền hơn khi đổi tốc độ: theo bậc (28 chiều, bậc 0,5–2 × f_r).

## Mục đích sử dụng
- Phát hiện sai khác so với trạng thái bình thường của MỘT thiết bị đã có dữ liệu chuẩn. Không phân loại loại lỗi.
- Không dùng cho thiết bị/chế độ vận hành khác khi chưa hiệu chỉnh lại ngưỡng.

## Dữ liệu
- Huấn luyện: chỉ cửa sổ bình thường. Đánh giá: chia theo phiên (GroupKFold 5 × 5 hạt giống), bỏ-một-tốc-độ
  (có/không hiệu chỉnh lại ngưỡng); kiểm định ngoài trên CWRU (48 kHz, 4 mức tải). Xem `docs/datasheet.md`.

## Chỉ số (trung bình ± độ lệch chuẩn qua 5 hạt giống; đơn vị %, trừ AUC)
| Thiết lập | AUC | Phát hiện | Báo động giả (cửa sổ) | Phiên BT bị báo |
|---|---|---|---|---|
| Chia theo phiên, dải tần | 0,809 ± 0,045 | 50,0 ± 5,2 | 14,6 ± 5,3 | 28,9 ± 8,2 |
| Chia theo phiên, theo bậc | 0,735 ± 0,043 | 39,8 ± 7,1 | 12,6 ± 9,2 | 27,8 ± 14,1 |
| Bỏ-một-tốc-độ, dải tần | 0,676 ± 0,017 | 78,0 ± 7,5 | 63,3 ± 13,3 | 95,6 ± 4,2 |
| … hiệu chỉnh lại ngưỡng | 0,681 ± 0,009 | 52,3 ± 1,9 | 22,6 ± 7,3 | 57,3 ± 14,4 |
| Bỏ-một-tốc-độ, theo bậc | 0,692 ± 0,027 | 52,7 ± 11,4 | 36,2 ± 16,7 | 61,1 ± 15,3 |
| … hiệu chỉnh lại ngưỡng | 0,703 ± 0,010 | 43,3 ± 10,1 | 14,2 ± 5,2 | 40,0 ± 11,9 |
| Đối chứng chỉ dùng f_r (chia theo phiên) | 0,693 ± 0,033 | 42,5 ± 3,8 | 13,7 ± 5,2 | 21,1 ± 4,2 |

Theo loại lỗi (chia theo phiên, dải tần): mất cân bằng 82,2 ± 16,6, cọ xát 44,6 ± 14,7,
lỏng chân đế 20,3 ± 6,3; trên các phiên lỗi cùng tần số quay với dữ liệu huấn luyện: 49,1 ± 10,7
(đối chứng chỉ f_r: 7,1 ± 3,0). Khi phát hiện được, độ trễ trung vị ≈ 3 s (mức tối thiểu của luật 3-trong-5).

## Hạn chế và rủi ro
- Báo động giả cao hơn nhiều so với mục tiêu 1 %, do biến thiên giữa các phiên bình thường (tốc độ trôi, cách gắn);
  một phiên bình thường bất thường trong tập kiểm định có thể làm ngưỡng tăng hàng trăm lần.
- Không phát hiện được lỏng chân đế ở vị trí gắn này. Ngưỡng không chuyển sang tốc độ mới (cần hiệu chỉnh lại).
- Chỉ kiểm tra trên một quạt, một điện thoại; f_s 100 Hz không thấy lỗi tần số cao.
- Rủi ro: báo động giả gây dừng máy không cần thiết; biện pháp: luật k-trong-m, hiệu chỉnh ngưỡng theo chế độ,
  kết hợp ngưỡng tuyệt đối ISO 10816/20816.
