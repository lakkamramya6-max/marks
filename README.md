# Marks Predictor

Predicts a student's final mark from four inputs. data.csv is SYNTHETIC (randomly generated, 500 rows).

## Files
- data.csv: training data
- train.py: trains two models, saves the better one as model.pkl
- app.py: Flask server (the /predict API)
- templates/index.html: web page with JavaScript
- requirements.txt, .python-version: tell Render what to install

## 1. Run on your computer (Python 3.12 or newer)
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python train.py
    python app.py
Open http://127.0.0.1:5000

## 2. Put it on GitHub
Create an empty repository named marks-predictor on github.com (no README), then run inside this folder:

    git init
    git add .
    git commit -m "Marks predictor"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/marks-predictor.git
    git push -u origin main

## 3. Deploy on Render
1. Sign in at render.com with GitHub.
2. New > Web Service > choose marks-predictor.
3. Language: Python 3
4. Build Command:  pip install -r requirements.txt && python train.py
5. Start Command:  gunicorn app:app
6. Instance type: Free, then deploy.
Your site gets an address ending in onrender.com.

A free service sleeps after 15 minutes without traffic, so the next visit is slow.

## Updating
    git add .
    git commit -m "Describe the change"
    git push
Render redeploys automatically.

## Using your own data
Replace data.csv, then change the column names in train.py and app.py, the limits in app.py and the inputs in index.html.
