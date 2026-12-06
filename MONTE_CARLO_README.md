# Monte Carlo Engine (Member 4)

محاكاة مخاطر محفظة استثمارية بملايين السيناريوهات في 3 أوضاع تنفيذ: **sequential / multiprocessing / Dask distributed**.

## 1. الفكرة
محفظة 30 أصل (`data/market_asset_parameters.csv`) بقيمة ابتدائية `V0 = 1,000,000$`.
كل simulation = سيناريو سوق عشوائي واحد، بيتحسب منه عائد المحفظة بعد `horizon_days` (الافتراضي 21 يوم تداول، قابل للتغيير).

### Market Model (Correlated GBM)
```
T   = horizon_days / 252
r_i = (mu_i - sigma_i²/2)·T + sqrt(T)·sigma_i·(L z)_i        z ~ N(0, I),  L Lᵀ = corr
V_T = V0 · Σ_i w_i · exp(r_i)                                 قيمة المحفظة النهائية
R   = V_T / V0 - 1                                            عائد المحفظة
```
- `mu, sigma, w` من ملف الـ parameters (الأوزان بتتعمل لها normalize لأن مجموعها 1.000001).
- الـ correlation متقدّر من `market_daily_returns.csv`. (في الداتا الحالية متوسطه ≈ 0.002، يعني الأصول شبه مستقلة.)
- التوزيع النهائي للـ GBM معروف بالظبط، فمفيش time-stepping، وكمان للـ mean والـ std قيم تحليلية (`analytic_moments`) بنستخدمها للتحقق.
- لو الـ correlation singular (أصول مترابطة 100%) بيتحل بـ eigen-decomposition بدل Cholesky.

### العلاقة بين Return وقيمة المحفظة
`V_T = V0·(1 + R)`. الـ output بيدّي القيمتين: `mean_return` و`expected_final_value`، `worst_return` و`worst_final_value`، `worst_10_returns` و`worst_10_final_values`، `best_final_value`، و`final_value_percentiles` (5/25/50/75/95). مش بنخزّن القيم النهائية لكل السيناريوهات (10M قيمة = 80MB)، بنخزّن ملخصات قابلة للدمج فقط.

## 2. الـ Flow
```
SimulationConfig + MarketModel
 → build_model → build_chunks (chunk_ranges بتاعة Member 5)
 → الـ mode المختار بينفّذ simulate_chunk لكل chunk
 → كل chunk بيرجّع ملخص صغير (n, mean, M2, n_loss, min, max, worst-10, histogram, under/overflow)
 → merge_partials (Chan's algorithm، مرتّب بـ chunk_id) → finalize_statistics → result dict
```
| Mode | التنفيذ |
|---|---|
| sequential | `for` loop في process واحدة |
| multiprocessing | `multiprocessing.Pool`؛ dynamic = كل process تاخد الـ chunk اللي بعده، static = توزيع round-robin قبل التنفيذ |
| distributed | Dask عن طريق `distributed_infrastructure`: `create_cluster`, `submit_tasks` (dynamic), `submit_static`, `run_with_retry`, `iter_completed` |

### التحكم في BLAS threads
كل process (الـ driver في sequential، كل pool process، كل Dask worker) بتشتغل بـ **BLAS thread واحد** عن طريق `threadpoolctl` (`monte_carlo/threads.py`)، وبتتطبّق وقت التشغيل فمش مهم numpy اتعمل له import قبل ولا بعد (pytest/conftest بيعمل import لـ numpy قبل أي حاجة). متغيرات البيئة `OMP_NUM_THREADS...` في `__init__.py` مجرد safety net إضافي. القيمة الفعلية بتتسجل في `performance["blas_threads_in_effect"]` ومتختبرة بـ `threadpool_info()` في الاختبارات. في sequential الحد بيتشال بعد التنفيذ (مبنغيّرش إعدادات الـ process بتاعتك بشكل دائم).

## 3. الـ Metrics
**دقيقة (exact):** n، mean، std، probability of loss، min/max، أسوأ 10 نتايج.
**تقريبية:** VaR وExpected Shortfall والـ percentiles بتتحسب من histogram (10,000 bin على mean ± 12 std، والحد الأدنى -100%).

- دقة تحديد الـ VaR مرتبطة بعرض الـ histogram bin (≈ 36$ على محفظة 1M$ في الإعدادات الافتراضية)، وبيتسجل العرض في `var_resolution_usd`. أما الـ Expected Shortfall (ES) فهو تقدير تقريبي إضافي؛ لأنه بيستخدم متوسط قيم الـ bin لتقدير الجزء المطلوب من الـ tail. الدقة الفعلية كمان بتتأثر بخطأ العينة الطبيعي، اللي بيقل تقريبًا بـ 1/√N.
- القيم اللي برا نطاق الـ histogram بتتعد: `histogram_underflow` / `histogram_overflow`. لو الـ quantile وقع في bin طرفي مقصوص، أو الـ tail فيه أقل من 100 simulation، بتظهر رسالة في `statistics["warnings"]`.
- الـ VaR/ES بتتقدّم كـ **خسارة موجبة** (قيمة سالبة = لسه ربح).
- `se_mean_return` و`se_probability_of_loss` بيقيسوا أثر عدد الـ simulations على الدقة.

## 4. Progress / Stop / Monitoring
- `progress_cb(dict)` بيتنادى بعد كل chunk وكل ~0.2 ثانية أثناء الشغل. المفاتيح: `completed_tasks, failed_tasks, pending_tasks, total_tasks, progress, elapsed, active_workers, workers_seen, cpu_percent, process_cpu_percent, memory_mb`.
- **`active_workers`** = عدد الـ workers اللي بتنفّذ task *دلوقتي*: sequential = 1 طول التشغيل؛ multiprocessing = عدّاد مشترك بيزيد/ينقص عند بداية/نهاية كل task؛ Dask = بنسأل كل worker عن الـ tasks اللي بتتنفّذ فعلاً (`active_workers_source`). **`workers_seen`** = عدد اللي اشتغلوا لحد دلوقتي.
- `stop_event`: في static multiprocessing كل chunk بيتبعت للـ driver أول ما يخلص، والـ stop بيتفحص بين الـ chunks، فبيستجيب بعد أقصى chunk واحد لكل process (مش بعد batch كامل). النتيجة الجزئية بتتحسب من الـ chunks المكتملة، و`unfinished_chunks` و`pending_tasks` بيقولوا اللي ما اتنفّذش.
- `timeout` اختياري: عند انتهاء المهلة، يرجع التنفيذ `timed_out=True` مع نتيجة جزئية. طريقة الإيقاف بتختلف حسب الـ mode: sequential بيفحص المهلة بين الـ chunks، وdynamic multiprocessing بينهي الـ pool، بينما static multiprocessing يطلب من الـ workers التوقف بعد الـ chunk الحالية. أما Dask فيطلب إلغاء الـ futures المتبقية، لكن الإيقاف الفعلي للمهام الجارية مش مضمون فورًا.

## 5. تعريفات الزمن والـ overhead
- `execution_time` = إنشاء الـ tasks + الحساب + الدمج، **من غير** start-up بتاع الـ Pool/Cluster. `total_time_with_startup` بيشمله.
- Speed-up/Efficiency في `compare_results` محسوبين بـ `execution_time` للطرفين (`speedup_basis`)، وفي عمود منفصل `speedup_with_startup` بـ `total_time_with_startup` للطرفين. مبنخلطش بينهم.
- `estimated_non_compute_overhead` (وبنفس القيمة `communication_overhead` للتوافق مع `performance.adapters`) = زمن الـ compute phase − (مجموع أزمنة الـ tasks ÷ عدد الـ workers). **ده تقدير مش قياس مباشر للشبكة**: بيشمل الإرسال والـ serialization وعدم توازن الحمل وانتظار الـ workers. الحاجة المقيسة فعلاً هي `result_bytes` (حجم النتايج الراجعة).

## 6. Reproducibility
كل chunk له random stream ثابت `SeedSequence(seed, spawn_key=(chunk_id,))`، فنفس الـ seed ونفس الـ chunk size ونفس الإعدادات يدّوا نفس السيناريوهات في الـ 3 modes، ومهما كان الـ worker. الحدود: ده مضمون على نفس الجهاز ونفس إصدارات numpy/BLAS؛ على أجهزة أو منصات مختلفة آخر خانات عشرية ممكن تختلف، **فمنقارنش بـ `==`** وإنما بـ tolerance (الاختبارات بتستخدم 1e-12). تغيير الـ chunk size بيغيّر الـ streams، فالنتايج بتتقارب إحصائياً بس مش متطابقة.

## 7. Fault tolerance (الحدود)
| الحالة | السلوك |
|---|---|
| Dask dynamic (`run_with_retry`) | لو worker مات، Dask بيعيد جدولة الـ tasks بتاعته؛ `retries` بيعيد الـ tasks اللي رمت exception. اتجربت: النتيجة بعد قتل worker مطابقة لتشغيل من غير فشل |
| Dask static | الـ task مثبّتة على worker معين، لو مات مبتتنفّذش تاني، فالـ engine بيرفض `kill_worker_after` مع static (واستخدم `timeout` لتجنب الانتظار الأبدي) |
| multiprocessing | `Pool` مفيهوش recovery: لو process ماتت الـ task بتضيع. بنعالج بس الـ exceptions العادية (task تفشل = تتعد failed) |
| task failure | exception جوه الـ chunk → `failed_tasks` وبتتشال من الإحصائيات، `status="partial"` |
- التمييز: *task failure* (exception) ≠ *worker failure* (process ماتت) ≠ *retry* (إعادة نفس الـ task) ≠ *rescheduling* (Dask ينقلها لـ worker تاني).
- `kill_worker_after` بيشتغل بس على cluster الـ engine نفسه بيعمله (`client=None`)؛ لو مررت `client` بيرفض إلا مع `allow_external_kill=True`، عشان ميقتلش worker في cluster حد تاني بيستخدمه.
- الأحداث (`fault_events`) بنفس أسماء Member 7: `worker_killed, worker_lost, worker_joined, recovery_summary, kill_skipped`.
- **ملاحظة تنسيق مع Member 7:** `FaultTolerantRunner` عنده نفس الفكرة (kill + detect + retry) لدوال عامة. المجلد اتنقل لـ `fault_tolerance/` في جذر المشروع (من غير مسافة) وبقى importable: `from fault_tolerance import FaultTolerantRunner`. الـ Monte Carlo لسه بيستخدم الـ injector بتاعه الداخلي (`kill_worker_after`) ومعتمدش على `FaultTolerantRunner`؛ لو اتقرر بعدين إن الـ mode التالت يستخدمه، الواجهة واحدة: `run(func, tasks, scheduling, kill_worker_after, ...)`.

## 8. التشغيل
```bash
pip install -r requirements.txt          # فيه threadpoolctl
python -m pytest test_monte_carlo.py -q  # أو: python test_monte_carlo.py  (~1.5 دقيقة)
python test_monte_carlo.py --full        # + مقارنة 10M في الـ 3 modes

python run_monte_carlo_benchmark.py                     # 100K/1M/10M × 3 modes (يكتب results/monte_carlo/)
python run_monte_carlo_benchmark.py --experiment all    # + chunk size, scheduling, accuracy
```
على Windows أي سكريبت لازم يكون فيه `if __name__ == "__main__":`.

## 9. النتايج
### الدقة والتطابق بين الـ 3 modes (من تشغيل فعلي، `results/monte_carlo/monte_carlo_modes_statistics.csv`)
seed=42، chunk=100K، horizon=21 يوم، 1M$:

| N | Mean return | P(loss) | VaR 95% | VaR 99% | ES 95% | أسوأ نتيجة | أقصى فرق بين الـ 3 modes |
|---|---|---|---|---|---|---|---|
| 100,000 | 0.006963 | 32.53% | $17,454 | $27,441 | $23,536 | -5.08% | 0 |
| 1,000,000 | 0.006956 | 32.54% | $17,515 | $27,356 | $23,550 | -6.44% | 0 |
| 10,000,000 | 0.006973 | 32.47% | $17,545 | $27,371 | $23,574 | -6.59% | 0 |

### أداء أوضاع التنفيذ (Benchmark Performance)

تم قياس الأداء على جهاز Windows 10 يحتوي على 4 Physical Cores و8 Logical Cores و15.78 GB RAM.

| Simulations | Mode | Workers | Execution Time (s) | Total Time with Startup (s) | Speedup |
|---|---|---:|---:|---:|---:|
| 100K | Sequential | 1 | 0.158 | 0.158 | 1.00x |
| 100K | Multiprocessing | 2 | 0.107 | 1.803 | 1.48x |
| 100K | Dask | 2 | 0.140 | 0.154 | 1.13x |
| 1M | Sequential | 1 | 1.202 | 1.202 | 1.00x |
| 1M | Multiprocessing | 2 | 0.604 | 2.227 | 1.99x |
| 1M | Multiprocessing | 8 | 0.383 | 3.268 | 3.14x |
| 1M | Dask | 2 | 0.758 | 0.778 | 1.59x |
| 1M | Dask | 8 | 0.468 | 0.657 | 2.57x |
| 10M | Sequential | 1 | 11.854 | 11.854 | 1.00x |
| 10M | Multiprocessing | 2 | 6.002 | 7.678 | 1.97x |
| 10M | Multiprocessing | 8 | 3.015 | 5.949 | 3.93x |
| 10M | Dask | 2 | 6.992 | 7.012 | 1.70x |
| 10M | Dask | 8 | 3.571 | 3.718 | 3.32x |

**Notes:**
- Execution Time excludes Pool/Cluster startup, while Total Time includes startup.
- Speedup is calculated using Execution Time relative to Sequential.
- At 100K, only one chunk was created, so only one worker performed the computation even when more workers were requested.
- For 10M simulations, Multiprocessing with 8 workers achieved the best computation time, while Dask with 8 workers achieved the best total time including startup.

القيمة التحليلية للـ mean = 0.006976 والـ std = 0.015075.

### أثر عدد الـ simulations على الدقة (`monte_carlo_accuracy.csv`, 10 seeds لكل حجم)
| N | RMSE للـ mean | اتساع VaR95 بين الـ seeds |
|---|---|---|
| 100,000 | 4.09e-05 | $63 |
| 1,000,000 | 1.10e-05 | $40 |
| 10,000,000 | 3.25e-06 | $8 |

الخطأ بيقل تقريباً بـ √10 لكل زيادة 10 أضعاف (10 seeds بس فالـ VaR spread فيه تذبذب).
>الجدول الخاص بالدقة يعرض نتائج إحصائية لا تعتمد على عدد الـ CPU cores. أما نتائج الأداء (Execution Time / Speedup) المعروضة أعلاه، فهي ناتجة عن تشغيل فعلي على جهاز Windows 10 يحتوي على Intel CPU (4 Physical Cores و8 Logical Cores) وذاكرة RAM بحجم 15.78 GB. قد تختلف أزمنة التنفيذ عند إعادة التشغيل أو استخدام جهاز مختلف. يمكن إعادة تشغيل الـ benchmark بالأوامر المذكورة في قسم التشغيل، وستُحفظ النتائج وبيانات الجهاز في `results/monte_carlo/`، بما فيها `environment.json`.

## 10. Known limitations
- VaR/ES/percentiles تقريبية (حدّها فوق)، والـ mean/std/P(loss)/worst دقيقة.
- النموذج terminal-GBM (مفيش مسارات يومية ولا fat tails).
- `active_workers` في sequential بيتحدّث بين الـ chunks (الـ loop بتشتغل في thread واحد).
- الذاكرة مجموع كل العمليات، مش per-worker.
- multiprocessing مفيهوش worker recovery، وstatic Dask مفيهوش recovery.
- chunk صغير جداً (≈1000) بيعمل آلاف الـ tasks وoverhead عالي (حجم الـ histogram المرتجع لكل chunk ≈ 160KB).
