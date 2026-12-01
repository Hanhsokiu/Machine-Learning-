# Đề tài 8 – PCA, SVD và xấp xỉ hạng thấp: phát hiện bất thường thiết bị quay từ tín hiệu rung

Mã nguồn cho Phần A (cài đặt từ đầu bằng NumPy), Phần C (thí nghiệm kiểm chứng) và Phần D
(ứng dụng). Báo cáo LaTeX (Phần B, chứng minh) đặt trong `reports/latex/`.

## Cấu trúc

```
lowrank/              # Phần A – thư viện tự cài đặt, chỉ dùng NumPy/SciPy
  pca.py              # A1  PCAEig (eigh hiệp phương sai), PCASVD (SVD dữ liệu quy tâm)
  rsvd.py             # A2  SVD ngẫu nhiên Halko–Martinsson–Tropp, lặp lũy thừa
  ipca.py             # A2  PCA tăng dần (Ross et al. 2008), hiệu chỉnh trung bình, hệ số quên
  kpca.py             # A3  PCA hàm nhân RBF + sai số tái tạo trong không gian đặc trưng
  linear_ae.py        # A3  bộ tự mã hóa tuyến tính, gradient viết tay
  monitor.py          # A4  T² Hotelling, SPE; giới hạn χ², F, Jackson–Mudholkar, Box, thực nghiệm
  features.py         # D   đọc phyphox/CWRU, nội suy lưới đều, cửa sổ, đặc trưng dải tần & theo bậc
  simulate.py         # D   mô phỏng rung quạt – CHỈ để chạy thử pipeline
tests/test_vs_sklearn.py   # Phần A đối chiếu scikit-learn (9 kiểm thử)
tests/test_webapp.py       # đọc ZIP phyphox, nhập thư mục, chống chồng phổ, manifest, giao diện web (16 kiểm thử)
experiments/
  c1_c2_pca_basics.py      # C1 kiểm chứng tính tay, C2 hiệp phương sai vs tương quan
  c3_johnson_lindenstrauss.py
  c4_svd_benchmark.py
  d_pipeline.py            # Phần D: chia theo phiên, 5 gập × 5 hạt giống, bỏ-một-tốc-độ (+ hiệu chỉnh ngưỡng),
                           #         đối chứng chỉ dùng tần số quay, kết quả từng phiên
  phone_figures.py         # hình + số liệu mô tả dữ liệu điện thoại thật (gọi từ make_figures.py)
  cwru_validation.py       # kiểm định ngoài trên dữ liệu thật CWRU
  make_figures.py, make_tables.py  # sinh hình và bảng LaTeX cho báo cáo
reports/latex/             # báo cáo LaTeX (main.tex, chapters/, generated/)
reports/results/           # kết quả JSON
reports/figures/           # hình PDF
scripts/get_cwru.sh        # tải dữ liệu CWRU
scripts/import_phyphox.py  # nhập cả thư mục ZIP phyphox -> data/raw + data/manifest.csv
data/raw/                  # 45 tệp ZIP phyphox gốc của nhóm (+ khac/iphone11.zip: điện thoại nằm yên)
data/manifest.csv          # danh mục 45 phiên (s001–s045 theo thời điểm ghi)
docs/datasheet.md, docs/model_card.md
```

## Chạy bằng giao diện web (khuyên dùng)

```bash
python web_app.py   # mở http://127.0.0.1:8000
```

| Khu vực | Chức năng |
|---|---|
| Chạy / Từng bước | chạy từng bước hoặc tất cả; thanh tiến độ; nút **Dừng**; tải lại trang vẫn theo dõi tiếp |
| Dữ liệu điện thoại | kéo-thả CSV/ZIP của phyphox hoặc nhập cả thư mục, tự tạo `data/manifest.csv`, kiểm tra fs/độ đều/khoảng hở, tần số quay, mức rung, xem tín hiệu và phổ |
| Giám sát T²/SPE | biểu đồ T²/SPE theo thời gian, ngưỡng, vùng báo động, phân rã đóng góp T² và SPE (điện thoại hoặc CWRU) |
| Kết quả | Phần A–B, Phần C, CWRU, Phần D, báo cáo PDF |

Mã nguồn giao diện: `webapp/` (`server.py`, `runner.py`, `datastore.py`, `analysis.py`, `static/`).
Máy chủ chỉ phục vụ chính máy của bạn (127.0.0.1, kiểm tra Host/Origin).

## Chạy nhanh (một lệnh)

```bash
pip install -r requirements.txt
python run_all.py            # chạy toàn bộ, in bảng tổng kết ĐẠT/LỖI/BỎ QUA
python run_all.py --test     # chỉ kiểm thử (~5 s)
python run_all.py --download # tự tải dữ liệu CWRU nếu chưa có
python run_all.py --full     # chạy lại cả C4 (~7 phút) và demo mô phỏng
```

## Tái lập

```bash
conda env create -f environment.yml && conda activate de-tai-8   # hoặc: pip install -r requirements.txt
make test                  # 9 kiểm thử đối chiếu sklearn (~3 s)
make partC                 # C1–C4 (C4 ~7 phút)
bash scripts/get_cwru.sh   # tải dữ liệu thật CWRU (~630 MB, từ GitHub)
make cwru                  # kiểm định ngoài trên CWRU (~1 phút)
make demo                  # pipeline Phần D trên dữ liệu mô phỏng (chỉ để kiểm thử)
make partD                 # pipeline Phần D trên dữ liệu điện thoại (data/manifest.csv)
make report                # sinh hình + bảng + biên dịch reports/latex/main.pdf
```

Mọi con số trong báo cáo được sinh tự động từ `reports/results/*.json` bởi `experiments/make_tables.py`.
Khi chưa có `phone_*.json`, các bảng Phần D trong báo cáo hiện khung đỏ "CHƯA CÓ DỮ LIỆU THẬT".

## Dữ liệu điện thoại
45 phiên của nhóm (ghi 30/11 và 01/12/2026, iPhone 11, phyphox, 100 Hz) đã được nhập sẵn trong `data/`.
Nhập thêm (tên tệp dạng `<trạng thái>_muc<tốc độ>_<lần>.zip`, trạng thái: binhthuong/matcanbang/longchande/coxat):

```bash
python scripts/import_phyphox.py D:\ML\DuLieuQuat   # hoặc nút "Nhập" ở tab Dữ liệu điện thoại
```

Quy trình ghi: Phụ lục A của báo cáo. Thẻ dữ liệu: `docs/datasheet.md`; thẻ mô hình: `docs/model_card.md`.

Mọi hạt giống ngẫu nhiên được cố định (`SEEDS = [0..4]`); kết quả báo cáo dạng trung bình ± độ lệch chuẩn
trên 5 lần chạy; ngưỡng và siêu tham số chỉ chọn trên tập kiểm định (phiên riêng).

## An toàn thí nghiệm
Chỉ thay đổi cấu hình khi đã rút phích điện; giữ nguyên lồng bảo vệ; không đưa tay/vật vào vùng cánh quay.
