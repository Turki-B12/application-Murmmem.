# مُرمِم — SaaS ترميم الصور

## البنية
```
morammem-saas/
├── Dockerfile
├── railway.json
├── .env.example
├── backend/
│   ├── main.py         ← FastAPI + AI + Payment endpoints
│   └── requirements.txt
└── frontend/
    └── index.html      ← Landing Page كاملة
```

## إعداد المدفوعات

### Moyasar
1. سجّل على dashboard.moyasar.com
2. احصل على Secret Key
3. أضفه في Railway → Variables → MOYASAR_SECRET_KEY

### Tap Payments
1. سجّل على businesses.tap.company
2. احصل على Secret Key
3. أضفه في Railway → Variables → TAP_SECRET_KEY

## النشر على Railway
```bash
git init && git add . && git commit -m "مُرمِم v1"
# ارفع على GitHub → Railway → Deploy from repo
```

## متغيرات البيئة في Railway
```
MOYASAR_SECRET_KEY=sk_live_...
TAP_SECRET_KEY=sk_live_...
BASE_URL=https://your-app.up.railway.app
```
