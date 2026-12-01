# Deploy tren Render va Vercel

Ung dung duoc tach thanh backend Python tren Render va giao dien tinh tren Vercel.
Vercel phuc vu `webapp/static/`, chuyen `/api/*` va `/files/*` toi Render. Cau hinh
proxy nam trong `vercel.json`; neu doi URL backend Render, cap nhat cac `destination`
trong file nay.

## 1. Deploy backend tren Render

Tao Web Service tu repository `Hanhsokiu/Machine-Learning-`, branch `main`:

- Build Command: `pip install -r requirements.txt`
- Start Command: `python web_app.py --host 0.0.0.0 --port $PORT --no-browser`
- Health Check Path: `/api/results`

Render tao URL nhu `https://ten-service.onrender.com`. Trong Environment, dat:

- `ALLOWED_HOSTS`: hostname khong co scheme, vi du `ten-service.onrender.com`.

Chi can khai bao hostname nhu tren; backend tu cho phep ca hostname kem dung cong
`$PORT` ma Render dung cho health check (vi du `ten-service.onrender.com:10000`).

Luu URL Render day du de cau hinh Vercel o buoc tiep theo.

## 2. Deploy giao dien tren Vercel

Import cung repository GitHub, branch `main`. Chon Framework Preset `Other`, Root
Directory la repository root (`.`), khong dat Build Command. `vercel.json` cau hinh
Output Directory la `webapp/static` va khai bao day du `destination` cho cac rewrite;
khong can them `RENDER_BACKEND_URL` tren Vercel.

Sau khi Vercel deploy xong, lay domain production cua site, vi du
`https://ten-site.vercel.app`.

## 3. Cho phep Vercel goi API

Quay lai Render, them Environment Variable:

- `ALLOWED_ORIGINS`: origin cua Vercel, vi du `https://ten-site.vercel.app`.

Neu can Preview Deployments, co the liet ke them cac origin Preview phan cach bang dau
phay. Sau khi luu, redeploy Render. Cac POST API se duoc chap nhan tu cac origin nay.

Kiem tra `https://ten-site.vercel.app` de mo giao dien va
`https://ten-site.vercel.app/api/results` de kiem tra API proxy tra JSON.

## Luu tru tep

Render Free dung filesystem tam thoi: tep upload va ket qua tao luc app dang chay co the
mat khi service restart, sleep hoac deploy lai. Neu can giu cac tep nay lau dai, can
chuyen du lieu sang kho luu tru ben ngoai hoac bo sung persistent storage phu hop.
