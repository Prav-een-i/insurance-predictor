# 🏥 Medical Insurance Cost Predictor — Deployment Guide

---

## 📁 Project Structure

```
insurance-predictor/
├── app.py               ← Main Streamlit app
├── requirements.txt     ← Python dependencies
└── README.md            ← This file
```

---

## 🖥️ Run Locally

### Step 1 — Install Python
Make sure Python 3.9+ is installed: https://python.org

### Step 2 — Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the App
```bash
streamlit run app.py
```
App opens at → **http://localhost:8501**

---

## ☁️ Deploy to Streamlit Cloud (FREE — Recommended)

> Easiest option — no server needed, completely free!

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR_USERNAME/insurance-predictor.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud
1. Go to → **https://share.streamlit.io**
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repository, branch (`main`), and file (`app.py`)
5. Click **"Deploy"** → Live in ~2 minutes! 🚀

Your app URL: `https://YOUR_USERNAME-insurance-predictor.streamlit.app`

---

## 🚂 Deploy to Railway

### Step 1 — Add Procfile
Create a file named `Procfile` (no extension):
```
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

### Step 2 — Deploy
```bash
# Install Railway CLI
npm install -g @railway/cli
railway login
railway init
railway up
```

---

## 🟣 Deploy to Render

1. Push code to GitHub (see above)
2. Go to → **https://render.com** → New → Web Service
3. Connect your GitHub repo
4. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port=10000 --server.address=0.0.0.0`
5. Click **Create Web Service**

---

## 🐳 Deploy with Docker

Create `Dockerfile`:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app.py .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

```bash
docker build -t insurance-app .
docker run -p 8501:8501 insurance-app
```

---

## 🛠️ Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Port already in use | Run `streamlit run app.py --server.port=8502` |
| App slow on first load | Normal — models train on startup (~5 sec) |
| White screen on deploy | Check logs for missing dependencies |

---

## ✅ Recommended Deployment: Streamlit Cloud
- ✅ Free forever
- ✅ No server management
- ✅ Auto-deploys on GitHub push
- ✅ Custom subdomain included
