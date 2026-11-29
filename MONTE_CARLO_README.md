# Monte Carlo Engine (Member 4)

## الفكرة
محفظة 30 سهم (من `data/market_asset_parameters.csv`) بقيمة ابتدائية 1,000,000$.
كل Simulation = سيناريو سوق عشوائي واحد بيتحسب منه عائد المحفظة بعد `horizon_days` (الافتراضي 21 يوم تداول).

النموذج (Correlated GBM):
`r_i = (mu_i - sigma_i²/2)·T + sqrt(T)·sigma_i·(L·z)_i` ، `قيمة المحفظة = V0 · Σ w_i · exp(r_i)`
- `mu, sigma, w` من ملف الـ parameters
- الـ correlation من `market_daily_returns.csv` (و L = Cholesky للـ correlation)
- الـ weights بتتعمل لها normalize (الملف مجموعها 1.000001)

## الـ Metrics الناتجة
Average Return · Std · Probability of Loss · VaR (95%, 99%, أي مستوى) · Expected Shortfall · Worst-case (أسوأ نتيجة + أسوأ 10) · Standard Errors.

## الـ Flow
```
SimulationConfig + MarketModel
  → build_model      (Cholesky, drift)                       [driver]
  → build_chunks     (تقسيم N على tasks بـ chunk_ranges)     [driver]
  → المود المختار ينفّذ simulate_chunk على كل chunk          [workers]
       sequential: for loop | multiprocessing: Pool | distributed: Dask
  → كل chunk بيرجّع ملخص صغير (n, mean, M2, n_loss, min, max, worst-10, histogram)
  → merge_partials → finalize_statistics → result dict
```
- ليه ملخص مش القيم كلها؟ 10M قيمة = 80MB تتنقل. الملخص ~160KB لكل chunk.
- الـ VaR/ES بتتحسب من histogram (10,000 bin) → الخطأ ≤ عرض bin واحد (~$140 على 1M$).
- كل chunk له random stream ثابت `SeedSequence(seed, spawn_key=(chunk_id,))` ⇒ **نفس الـ seed + نفس chunk_size = نفس النتايج بالظبط في الـ 3 modes** (ودا اللي بيخلّي "مقارنة الدقة" مضبوطة، وبيخلّي الـ chunk اللي بيتعاد بعد موت worker يدّي نفس النتيجة).

## استخدام Infrastructure بتاعت Member 5
`create_cluster / close_cluster` · `chunk_ranges` · `submit_tasks` (dynamic) · `submit_static` (static) · `run_with_retry` (fault tolerance) · `iter_completed` (progress) · `speedup / efficiency`.

## التشغيل
```bash
pip install -r requirements.txt matplotlib
python test_monte_carlo.py            # الاختبارات (~1 دقيقة)
python test_monte_carlo.py --full     # + مقارنة 10 مليون
python run_monte_carlo_benchmark.py   # 100K / 1M / 10M × 3 modes → results/*.csv + charts
python run_monte_carlo_benchmark.py --experiment all   # + chunk size, scheduling, accuracy
```
على Windows لازم أي سكريبت يشغّل الـ engine يكون جواه `if __name__ == "__main__":`.
و`import monte_carlo` لازم يجي **قبل** numpy (بيضبط BLAS threads = 1 عشان الـ sequential يبقى فعلاً process واحدة).

## الاستخدام من الـ GUI
```python
import monte_carlo
from monte_carlo import SimulationConfig, run_simulation, load_market_data, generate_synthetic_market

market = load_market_data()                      # أو generate_synthetic_market(...)[0]
cfg = SimulationConfig(n_simulations=1_000_000, chunk_size=100_000, n_workers=4,
                       mode="distributed",       # sequential | multiprocessing | distributed
                       scheduling="dynamic",     # dynamic | static
                       seed=42, horizon_days=21)
result = run_simulation(market, cfg, client=None,          # client = Dask client بتاع الـ GUI (اختياري)
                        progress_cb=callback,              # بيتنادى بعد كل task
                        stop_event=threading.Event())      # Stop button
```
شغّل `run_simulation` في Thread منفصل عشان الـ GUI يفضل responsive. `progress_cb` بيستلم dict فيه: completed_tasks, failed_tasks, total_tasks, progress (0-1), elapsed, active_workers, cpu_percent, memory_mb.

الـ result فيه: `status`, `statistics`, `performance` (execution_time, startup_time, overhead, CPU, RAM, tasks…), `workers` (busy time/utilization لكل worker + load_imbalance), `tasks` (زمن كل task), `fault_events`, `resource_timeline`.
`flatten_result(r)` = صف CSV واحد · `compare_results(list)` = speedup/efficiency/فرق الدقة مقابل الـ sequential.

## Fault tolerance
`SimulationConfig(mode="distributed", kill_worker_after=1.0)` بيقتل worker في نص التشغيل، يكتشف الفشل، وDask يعيد الـ tasks. النتيجة بتطلع **مطابقة** لتشغيل من غير فشل. الأحداث في `result["fault_events"]`.
ملاحظات للتقرير: الـ static scheduling بيثبّت الـ tasks على worker معين فمش بتتعافى لو مات؛ وفي multiprocessing.Pool لو process ماتت الـ task بتضيع (مفيش recovery).

## ملاحظات القياس
- `execution_time` = إنشاء tasks + الحساب + الـ merge (من غير start-up بتاع الـ Pool/Cluster)، و`total_time_with_startup` بيشمله.
- `communication_overhead` تقدير = زمن الـ compute phase − (مجموع أزمنة الـ tasks ÷ عدد الـ workers) → بيشمل الإرسال والـ serialization والـ imbalance.
- chunk صغير (1000) = آلاف الـ tasks = overhead عالي جداً؛ chunk كبير = overhead قليل بس load balance أضعف.
- الـ data الحقيقية الـ correlation بين الأسهم فيها ≈ 0.002 (شبه مستقلة)، فالـ std بتاع المحفظة قليل.
