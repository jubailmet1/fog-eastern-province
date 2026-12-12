# توقع الضباب – المنطقة الشرقية

موقع ثابت (`site/`) يقرأ `site/forecast.json`، ومهمة GitHub Actions تحدّثه كل 3 ساعات.

## النشر
1. ارفع كامل هذا المجلد إلى مستودع GitHub جديد.
2. في Netlify: Add new site → Import from Git → اختر المستودع (إعدادات النشر في netlify.toml: المجلد `site`).
3. في GitHub → Actions → update-forecast → Run workflow (للتشغيل الأول).
4. كل تحديث ناجح يرفع `site/forecast.json` فيعيد Netlify نشر الصفحة تلقائيًا.

## مهم
- النماذج تجريبية. لا تعتمد عليها وحدها في قرارات السلامة.
- Open-Meteo مجاني للاستخدام غير التجاري فقط. راجع شروطه إن كان الموقع علنيًا أو تجاريًا.
- التدريب وإعادة بناء النماذج: انظر الكود في `fogcast/` (train, final_train, calibrate).
