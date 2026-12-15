# توقع الضباب – المنطقة الشرقية

موقع ثابت على GitHub Pages، تحدّثه مهمة GitHub Actions كل 3 ساعات تلقائيًا.

- الصفحة الرئيسية: `site/index.html` (تقرأ `site/forecast.json`)
- سجل التحقق: `site/verification.html` (يقرأ `site/verification.json`)
- الرابط: https://jubailmet1.github.io/fog-eastern-province/

## كيف يعمل
1. `fogcast.live` يجلب آخر رصد METAR (IEM) وتوقعات الطقس (Open-Meteo)، ويحسب احتمال الضباب الخفيف حتى 24 ساعة.
2. يسجّل كل توقع في `data/forecast_log.csv`، وبعد حدوث الوقت يقارنه بالرصد في `data/verified.csv`.
3. المهمة ترفع الملفات الجديدة، ثم تنشر مجلد `site/` على GitHub Pages.

## التشغيل الأول أو اليدوي
GitHub ← Actions ← update-forecast ← Run workflow. وتفعيل Pages: Settings ← Pages ← Source: GitHub Actions.

## مهم
- النماذج تجريبية. لا تعتمد عليها وحدها في قرارات السلامة.
- المحطة OEJB (الجبيل) لا يتوفر لها رصد حديث، فتظهر «غير متاح».
- Open-Meteo مجاني للاستخدام غير التجاري فقط. راجع شروطه إن كان الموقع تجاريًا.
- التدريب وإعادة بناء النماذج: انظر `fogcast/` (train, final_train, calibrate). البيانات الخام الكبيرة غير مرفوعة.
