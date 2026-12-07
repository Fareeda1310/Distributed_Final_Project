# تعديلات P7 / P8 / P9 + فحص الـ GUI

## الحالة بعد الفحص
- P7 (Sequential بـ Core واحد): الكود الحالي في الريبو بيعمل threadpool_limits(1) أثناء الـ fit، والـ sequential طلع 0.96-1.00 core. مفيش تعديل مطلوب في الكود. اتأكد على جهازك بـ performance/diagnose_sequential_cores.py.
- P9 (توقيت المراقبة): الكود الحالي بيقيس CPU والـ Memory على الـ timed phase بس (monitor_scope = "timed phase"). الـ PDF اللي بعتّه متولد من نتائج قديمة (window 100x). لازم تعيد التجارب.
- P8: كانت موجودة في الـ GUI وتم إصلاحها (تحت).

## التعديلات
1. experiment_manager/runners.py: default_kmeans_chunk_size() — لو الـ chunk فاضي بياخد نفس القيمة في كل الـ modes (~20 chunk، حد أدنى 1000 نقطة) بدل 100000 / 20000 / 33334.
2. gui/adapters/experiment_manager_adapter.py: الـ chunk الفاضي بيتحول لقيمته الفعلية في الـ config المحفوظ + تحذير لو Repetitions أقل من 3.
3. gui/screens/configure_screen.py: Repetitions الافتراضي 3، والـ placeholder للـ chunk بقى "auto (same for all modes)".
4. requirements.txt: إضافة customtkinter (كانت ناقصة والـ GUI مكانش بيفتح بـ pip install -r requirements.txt).
5. حذف ملفين مكررين ميتين: gui/models/monitor_model.py و gui/utils/formatting.py (مش مستوردين من أي حتة).
6. اختبارات: gui/tests/test_p8_same_chunk_and_reps.py (جديد) + تحديث assertion في experiment_manager/tests/test_experiment_manager.py.

## التشغيل
pip install -r requirements.txt
python -m gui.main        (من root المشروع)
في الـ GUI: K-Means، نفس Data size ونفس Chunk size و Repetitions=3 لـ Sequential و Multiprocessing و Distributed.
