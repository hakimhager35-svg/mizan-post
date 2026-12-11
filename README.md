ميزان البوست — الموديل والواجهة

موديل BERT عربي صغير (asafaya/bert-mini-arabic) متدرّب على ASTD (9,694 تويتة، 4 تصنيفات).
الأرقام على 970 تويتة اختبار: دقة 68.25%، macro-F1 0.446، AUC للموضوعي ضد العاطفي 0.80.
التشغيل كله في المتصفح: ONNX int8 (11.8 ميجا) + onnxruntime-web. مفيش سيرفر ولا تكلفة.

الملفات:
- train_export.py — التدريب والتقييم وتصدير ONNX وبناء مجلد النشر.
- index.html و style.css و app.js — الواجهة والمحرك اللي بيشتغل في المتصفح.
- .github/workflows/deploy.yml — بيشغّل السكربت على GitHub Actions وينشر الناتج على Pages.

البناء والنشر بيحصلوا أوتوماتيك من GitHub Actions (train-and-publish) مع كل تعديل على main.
