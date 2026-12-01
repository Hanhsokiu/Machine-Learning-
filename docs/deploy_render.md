# Deploy backend tren Render

Tao mot Web Service tu repository GitHub, branch `main`, voi cau hinh:

- Build Command: `pip install -r requirements.txt`
- Start Command: `python web_app.py --host 0.0.0.0 --port $PORT --no-browser`
- Health Check Path: `/api/results`

Them hai Environment Variables trong Render:

- `ALLOWED_HOSTS`: hostname cua Render service, vi du `ten-service.onrender.com`.
- `ALLOWED_ORIGINS`: origin cua giao dien Vercel, vi du `https://ten-site.vercel.app`.

Neu co nhieu hostname/origin, phan cach cac gia tri bang dau phay. Chi nhap hostname vao
`ALLOWED_HOSTS` va origin day du (`https://...`) vao `ALLOWED_ORIGINS`.

Ung dung van chay local bang `python web_app.py`; mac dinh server chi lang nghe tren
`127.0.0.1:8000` va chi chap nhan Host/Origin local. Tren Render, host va port duoc
truyen bang command o tren, con hai danh sach allowlist duoc doc tu environment.
