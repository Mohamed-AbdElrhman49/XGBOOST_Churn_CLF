# Telecom Churn Predictor — Streamlit App

تطبيق Streamlit بيستخدم موديل XGBoost المتدرب في النوت بوك
`Customer_Churn_Prediction_RandomForest_vs_XGBoost.ipynb`، بنفس الـ
preprocessor والـ label encoder اللي عملتهم، وبـ threshold ثابت = 0.4
(زي ما تم اختياره في تحليل الـ Precision/Recall trade-off).

## 1) الملفات المطلوبة من النوت بوك

آخر خلية في النوت بوك ("Saving the trained model and label encoder")
بتحفظ الملفين دول بالفعل:

```python
with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_best, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
```

`xgb_best` هو الـ Pipeline الكامل (Preprocessor + Model)، فمفيش داعي
لأي حفظ إضافي أو تجهيز يدوي للبيانات.

## 2) رتّب المجلد كده

```
churn_app/
├── app.py
├── notebook.ipynb
├── requirements.txt
├── README.md
└── models/
    ├── xgb_model.pkl
    └── label_encoder.pkl
```

انقل الملفين دول من الـ Colab لمجلد `models/`.

## 3) شغّل محليًا

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4) الديبلوي (Streamlit Community Cloud)

1. ارفع الفولدر ده (بما فيه مجلد `models` بالملفين pkl) على GitHub repo.
2. روح على https://share.streamlit.io وربط الـ repo.
3. حدد `app.py` كملف رئيسي.
4. Deploy.

## ملاحظة مهمة عن التوافق (Compatibility)

الموديل اتحفظ بـ `pickle` باستخدام إصدار معيّن من `scikit-learn` و
`xgboost` (Colab). لو الإصدار المُثبّت هنا مختلف، ممكن تظهر أخطاء أو
تحذيرات عند تحميل الملف. لو حصل كده، شغّل داخل نفس الـ Colab:

```python
import sklearn, xgboost
print(sklearn.__version__, xgboost.__version__)
```

وحدّث `requirements.txt` بنفس الأرقام دي بالظبط.
