# Thẻ dữ liệu (Datasheet) – Bộ dữ liệu rung quạt điện gia dụng, Đề tài 8, Nhóm 06

Theo khung *Datasheets for Datasets* (Gebru et al., 2021). Bản đầy đủ: Phụ lục B và mục 5.2 của báo cáo.

## 1. Động cơ
- Mục đích: đánh giá phát hiện bất thường dựa trên PCA cho thiết bị quay, dùng cảm biến điện thoại.
- Người tạo: Nhóm 06. Thời gian ghi: 30/11/2026 21:35–21:59 (6 phiên) và 01/12/2026 10:00–12:37 (39 phiên).

## 2. Thành phần
- 45 phiên (một tệp ZIP phyphox mỗi phiên), tổng 115 phút; mỗi phiên
  151–159 s. Sau khi bỏ 5 s đầu/cuối: 6393 cửa sổ 2 s, bước 1 s.
- Thêm `data/raw/khac/iphone11.zip`: 32 s điện thoại nằm yên, không có quạt (nhiễu nền RMS 0,0086 m/s²).

| Trạng thái | Mức tốc độ | Số phiên | f_r trung vị [min; max] (Hz) | RMS rung trung vị [min; max] (m/s²) |
|---|---|---|---|---|
| bình thường | 1 | 6 | 14,63 [11,25; 14,75] | 0,30 [0,09; 0,34] |
| bình thường | 2 | 6 | 16,63 [14,82; 16,76] | 0,30 [0,22; 0,39] |
| bình thường | 3 | 6 | 18,73 [18,07; 18,82] | 0,31 [0,29; 0,34] |
| mất cân bằng | 1 | 3 | 16,63 [16,51; 16,69] | 1,39 [1,38; 1,57] |
| mất cân bằng | 2 | 3 | 18,76 [18,57; 18,88] | 1,46 [1,43; 1,53] |
| mất cân bằng | 3 | 3 | 20,13 [20,01; 20,26] | 2,03 [1,94; 2,66] |
| lỏng chân đế | 1 | 3 | 13,25 [12,94; 14,07] | 0,29 [0,24; 0,44] |
| lỏng chân đế | 2 | 3 | 16,29 [15,88; 16,44] | 0,24 [0,19; 0,25] |
| lỏng chân đế | 3 | 3 | 18,51 [18,44; 18,51] | 0,29 [0,27; 0,34] |
| cọ xát | 1 | 3 | 17,19 [16,94; 17,26] | 0,44 [0,41; 0,48] |
| cọ xát | 2 | 3 | 18,82 [18,76; 18,88] | 0,87 [0,86; 0,90] |
| cọ xát | 3 | 3 | 20,20 [20,19; 20,26] | 1,00 [0,81; 1,15] |

- Thiết bị: quạt bàn Senko B1616 (47 W, 220 V/50 Hz, 3 cánh đường kính 39 cm, 3 tốc độ, lưu lượng gió 64,1 m³/phút,
  45 × 32 × 54 cm, 3,3 kg; nguồn: https://meta.vn/quat-ban-senko-b1616-p110383); iPhone 11 (Apple iPhone12,1) gắn trên hộp mô tơ,
  iOS 18.6.2, phyphox 1.2.1, thí nghiệm "Gia tốc có g".
- Lấy mẫu: 100 Hz ở mọi phiên; hệ số biến thiên Δt tối đa 8.5e-05; 0 khoảng hở.
- Không có dữ liệu cá nhân.

## 3. Quy trình thu thập (thực tế)
- Kịch bản: 6 phiên bình thường và 3 phiên mỗi loại lỗi ở mỗi mức tốc độ (Phụ lục A của báo cáo).
- Vị trí gắn điện thoại: trên hộp mô tơ (ảnh: `reports/figures/anh_gan_dien_thoai.jpg`).
- Khác kế hoạch: mỗi loại lỗi được ghi thành một khối liền (không xáo trộn thứ tự); tốc độ quay không đo độc lập.
- Ba đặc điểm cần biết khi dùng dữ liệu:
  1. Tần số quay thực trôi giữa các khối ghi (cùng mức 1: 11,25 Hz tối 30/11; 14,3–14,8 Hz phiên bình thường sáng 01/12;
     16,5–17,3 Hz khối mất cân bằng và cọ xát). Trạng thái lỗi vì vậy trùng với tốc độ khác.
  2. Điện thoại được gắn lại giữa các khối (góc nghiêng trục z 2,3–2,7° ở khối mất cân bằng, 7,5–12,3° ở các khối khác).
  3. Ở 100 Hz, hài 3×–5× của tần số quay bị chồng phổ về dưới 50 Hz.
- An toàn: mọi thay đổi cấu hình khi đã rút điện; lồng bảo vệ giữ nguyên.

## 4. Tiền xử lý
- Đọc trực tiếp ZIP gốc; nội suy về lưới đều 100 Hz; bỏ 5 s đầu/cuối. Không loại phiên nào.
- Nhập dữ liệu: `python scripts/import_phyphox.py <thư mục>` → `data/raw/` (nguyên bản) + `data/manifest.csv`
  (mã phiên s001–s045 theo thời điểm ghi đọc từ `meta/time.csv`).

## 5. Sử dụng
- Phù hợp: nghiên cứu phương pháp giám sát không giám sát với lỗi tần số thấp.
- Không phù hợp: kết luận về độ tin cậy của thiết bị công nghiệp; lỗi ổ lăn (cần f_s cỡ kHz).
- Khi so sánh trạng thái, nên kiểm soát tần số quay (xem cột "Lỗi cùng f_r" trong báo cáo).

## 6. Phân phối và bảo trì
- Giấy phép CC BY 4.0 (đề xuất); mã băm SHA-256 của từng tệp: `data/SHA256SUMS`.
