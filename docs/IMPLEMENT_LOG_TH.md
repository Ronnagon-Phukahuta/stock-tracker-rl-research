# บันทึกการพัฒนาและปรับแต่งระบบ (Implementation Log)

เอกสารนี้สรุปเส้นทางการพัฒนาโปรเจกต์ `stock-rl-research` แบบละเอียด ตั้งแต่ช่วงที่รันช้ามาก (ประเมิน ~9 ชั่วโมงต่อ 1M steps) จนถึงสถานะที่รันหลายโปรไฟล์พร้อมกันได้อย่างเสถียร พร้อม dashboard เปรียบเทียบแบบสด

---

## 1) จุดเริ่มต้นและเป้าหมาย

### ปัญหาตั้งต้น
- ระบบ RL สำหรับพอร์ตหุ้น (SAC/PPO + N-Body features) ทำงานได้ แต่รันค่อนข้างช้า
- throughput ต่ำช่วงแรก (ประมาณระดับที่คาดว่าใช้เวลาหลายชั่วโมงมากต่อ 1M steps)
- dashboard เดิมยังเน้นมุมมอง single-run และข้อมูลสรุปพื้นฐาน
- ต้องการทั้ง:
  - เร่งความเร็วให้ “วิจัยได้จริง”
  - เพิ่ม observability เพื่อดูคุณภาพการเรียนรู้ระหว่างรัน

### เป้าหมายที่ชัดเจน
1. ลดเวลา train ให้ใช้งานจริงได้ (จากชั่วโมงยาวมาก -> เร็วขึ้นแบบมีนัยสำคัญ)
2. เพิ่ม dashboard ให้ตอบโจทย์ research:
   - mean ± std
   - train vs test
   - action/weight distribution
   - live comparison หลาย run
3. ทำ pipeline ที่เหมาะกับงานหนักจริง (ไม่ใช่ demo)

---

## 2) เฟสแรก: ความถูกต้องของข้อมูลและ environment

ช่วงแรกโฟกัสความถูกต้องของข้อมูล/ลอจิกก่อน optimize เร็ว:

- ทำ **causal rolling z-score** เพื่อลด look-ahead bias
- ปรับ walk-forward split (`train`/`test`) ให้ชัด
- แก้ edge cases ของช่วง episode start ที่อาจว่าง (กรณีข้อมูลสั้นเกินกับ burn-in/episode_length)
- เพิ่มแนวคิด universe control:
  - `universe: full`
  - `universe_cap`
  - rank ตาม liquidity (`dollar_volume` / `volume`)
  - `universe_min_history_days` เพื่อกัน panel สั้นเกิน

ผลลัพธ์: baseline ทางข้อมูลและ split ดีขึ้น พร้อมสำหรับ optimize ต่อ

---

## 3) เฟส dashboard v1 -> v2 (เพื่อให้เห็น “ปัญหา” ระหว่างรัน)

## v1
- เพิ่ม callback logging ไป `train_log.jsonl`
- เพิ่ม `dashboard/server.py` และ `dashboard/index.html`
- polling `/api/status` แบบ realtime

## v2 (ยกระดับเพื่อใช้งานวิจัยจริง)
- เพิ่ม mean/std ใน eval metrics (Calmar/CAGR/Reward)
- เพิ่ม train vs test ใน log และ dashboard
- เพิ่ม weight distribution + turnover
- เพิ่ม GPU health widget (`/api/gpu` ผ่าน `nvidia-smi`)

เหตุผลสำคัญ: ถ้า observability ไม่พอ เราจะ optimize แบบเดาสุ่ม

---

## 4) คอขวดใหญ่ช่วงแรก (จากการใช้งานจริง)

จากการสังเกตและวัดในรันจริง พบคอขวดสำคัญหลายจุด:

1. **Force computation และ physics feature path ยังหนัก**
2. **มีงานซ้ำใน hot path**
3. **Eval block training เป็นช่วงๆ**
4. **หลาย worker precompute ซ้ำกัน**
5. **memory pressure สูง** ตอนรันหลายโปรไฟล์พร้อมกัน

---

## 5) การแก้แบบ “algorithmic first” (ไม่ใช่แค่ลดทรัพยากร)

แนวคิดหลักที่ใช้:
- ลด complexity ใน hot path
- ตัดงานซ้ำ
- amortize งานที่หลีกเลี่ยงไม่ได้
- เพิ่มระบบแชร์ผล precompute ข้าม process

### 5.1 Sparse Top-K Graph

เพิ่มโหมด sparse force:
- ใช้เพื่อนบ้าน Top-K จาก correlation (แทน fully-connected graph)
- ลดงานจากเชิง O(N^2) ไปใกล้ O(N*K)
- รองรับทั้ง NumPy และ JAX path

config ที่เพิ่ม:
- `force_topk_neighbors`

ผล: throughput ดีขึ้นทันทีเมื่อ N สูง

### 5.2 Dynamic Graph Refresh

จาก sparse คงที่ -> dynamic:
- เพิ่มการ recalculation adjacency ตามช่วง step
- ใช้ rolling correlation ล่าสุด

config ที่เพิ่ม:
- `force_topk_recompute_every_steps`

ผล: graph ปรับตาม regime ของตลาดได้ดีขึ้นโดยยังคุมต้นทุน compute

### 5.3 Stop the Double Work (impact สูง)

ก่อนแก้:
- ใน `portfolio_gym.step()` มี pattern:
  - `sim.step()` (คำนวณ force)
  - `sim.set_mass()` (คำนวณ force ซ้ำ)

หลังแก้:
- เพิ่ม `step_with_mass()` ใน `NBodyMarket`
- ทำทั้ง advance state + apply mass + compute force **รอบเดียว**

ผล: ลดงานหนักใน hot path ชัดเจน

### 5.4 Sparse PE ใน `physics_obs()`

ก่อนแก้:
- potential energy คำนวณจากเมทริกซ์เต็ม NxN ทุก step

หลังแก้:
- ใช้ adjacency list (Top-K) ในการคำนวณ PE
- fallback เป็น full matrix เมื่อไม่ได้เปิด sparse

ผล: ลด overhead ฝั่ง physics observation เพิ่มเติม

---

## 6) ลดงานที่ไม่ได้อยู่ใน “การเรียนรู้หลัก”

### 6.1 Eval scheduling ให้ไม่กระตุก

ปัญหา:
- eval แบบยิงเต็มก้อนทำให้ train กระตุกเป็นช่วง

การแก้:
- เปลี่ยน callback eval เป็น incremental/amortized:
  - `eval_episodes_per_tick` (เช่น 1)
  - สะสม buffer แล้วสรุป rolling mean/std ตาม `n_eval_ep`
- เปลี่ยน trigger จาก `n_calls` เป็น `num_timesteps` ให้แม่นกับ VecEnv

ผล:
- ลดอาการ freeze/drop ระหว่าง train
- dashboard อัปเดตสม่ำเสมอกว่า

### 6.2 ปรับ `eval_freq` ให้เหมาะกับ research loop

แนวคิด:
- `eval_freq` ต่ำเกินไป = noisy dashboard
- `eval_freq` สูงเกินไป = ไม่เห็นความคืบหน้าระหว่างรัน

ใช้ค่า balance:
- `eval_freq: 50_000`
- `eval_n_episodes: 1`
- `eval_episodes_per_tick: 1`
- `eval_include_train_region: false`

---

## 7) SubprocVecEnv และ multi-run tournament

เพิ่มการรองรับ train แบบหลาย worker:
- `n_envs`
- `vec_env: subproc|dummy`
- ปรับ agent wrapper ให้รองรับ VecEnv โดยไม่ Monitor ซ้ำ

ผล:
- throughput รวมดีขึ้น
- เปิดทางสู่ “แข่งหลายโปรไฟล์” แบบพร้อมกัน

---

## 8) Dashboard: จาก single-run ไปสู่ “Live Race”

## สิ่งที่เพิ่ม
- หน้า `leaderboard.html` สำหรับหลายรันพร้อมกัน
- ตาราง top-N + กราฟ overlay หลายเส้น
- เลือก metric และแกน X
- โหมด sort (`best` vs `live`)
- card “vital signs” ต่อ node/run
- ลิงก์ drill-down ไปหน้า detail ราย run

## API เพิ่ม
- `/api/runs`
- `/api/leaderboard`
- `/api/compare`
- `/api/status?run=...`
- `/api/gpu`

ผล: ใช้งานเชิงวิจัยแบบ “ดู race จริง” ได้

---

## 9) คอขวด RAM และแผน RAM-safe tournament

หลัง optimize CPU/GPU แล้ว พบว่า bottleneck หลักย้ายไป RAM:
- CPU/GPU utilization ยังมี headroom
- RAM สูงมากเมื่อรันหลายโปรไฟล์พร้อมกัน

แนวทางที่ใช้ทันที:
- แยกโปรไฟล์ safe/balanced/aggressive ให้ต่างชัด
- ปรับ `n_envs` และ `buffer_size` ตามระดับความสำคัญ
- แยก env config ต่อโปรไฟล์ด้วย `universe_cap` ต่างกัน

matrix ที่ลงมือจริง:
- SAFE: `n_envs=1`, `buffer_size=60_000`, `universe_cap=40`
- BALANCED: `n_envs=1`, `buffer_size=80_000`, `universe_cap=50`
- AGGRESSIVE: `n_envs=2`, `buffer_size=100_000`, `universe_cap=60`

ผล:
- รันพร้อมกันได้เสถียรกว่าเดิม
- fairness ของ race ดีขึ้น

---

## 10) Single Precompute Manager (ทำก่อนปัญหาใหญ่)

แนวคิด:
- ใน multi-process ถ้าทุก worker precompute พร้อมกันจะเปลือง RAM/เวลา

สิ่งที่เพิ่ม:
- cache lock orchestration (`.build.lock`) ต่อ cache key
- process แรกเป็น “manager” คำนวณ/เขียน cache
- process อื่นรอจน cache พร้อมแล้ว mmap-load
- มี timeout + fallback

ผล:
- ลด precompute thrash ตอน start พร้อมกัน
- ลด memory burst และ startup contention

---

## 11) ปัญหาระหว่างทางที่เจอและวิธีแก้

### 11.1 UnicodeDecodeError ใน config
- สาเหตุ: encoding ไฟล์ config ไม่ใช่ UTF-8
- แก้: rewrite ไฟล์ config ให้เป็น UTF-8 และ verify ด้วย Python parse

### 11.2 dashboard เหมือนไม่ realtime
- สาเหตุ: eval trigger เดิมอิง call-count ไม่เหมาะกับ VecEnv
- แก้: trigger ตาม `num_timesteps` + amortized eval

### 11.3 history ปนกันเวลา race ใหม่
- แก้: ล้าง `experiments/runs/*`, legacy log, precompute cache ก่อนเริ่มรอบใหม่

---

## 12) สถานะล่าสุด (Current State)

ระบบตอนนี้สามารถ:
- รัน 3 โปรไฟล์พร้อมกัน (safe/balanced/aggressive)
- เปรียบเทียบแบบ realtime บน leaderboard
- ใช้ sparse + dynamic graph
- ลดงานซ้ำใน hot path
- amortize eval เพื่อลดจังหวะกระตุก
- ใช้ precompute cache + single manager orchestration
- คุม RAM ดีขึ้นด้วย RAM-safe tournament config

โดยรวม: จากช่วงที่คาดว่า train ยาวมากจนใช้งานยาก -> กลายเป็น workflow วิจัยที่รันจริงได้

---

## 13) บทเรียนสำคัญจากโปรเจกต์นี้

1. **Observability มาก่อน optimization ที่ดี**
2. **Algorithmic fix มักคุ้มกว่าซื้อ resource อย่างเดียว**
3. **Bottleneck จะย้ายตำแหน่งเสมอ** (CPU -> GPU -> RAM -> I/O/coordination)
4. **Systems thinking สำคัญพอๆกับ model quality**
5. งาน RL production-minded ไม่ใช่ demo workflow ต้องจัดการทั้ง model + infra + ops

---

## 14) ข้อเสนอสำหรับรอบถัดไป (เมื่อผลวิจัยรอบนี้จบ)

- สรุปผล race แบบ standardized:
  - OOS Calmar / CAGR / MaxDD / turnover
  - stability และ time-to-quality
- นิยาม acceptance gate ก่อน promote model
- ตัดสินใจ cadence retrain (เช่น รายเดือน) ตามต้นทุนจริง
- ถ้าจะ scale ต่อ: พิจารณา shared-memory object store ระดับที่ลึกขึ้น

---

## ภาคผนวก: ไฟล์ config สำหรับ race

- RL profiles
  - `configs/rl_config_race_safe.yaml`
  - `configs/rl_config_race_balanced.yaml`
  - `configs/rl_config_race_aggressive.yaml`
- Env profiles
  - `configs/env_config_race_safe.yaml`
  - `configs/env_config_race_balanced.yaml`
  - `configs/env_config_race_aggressive.yaml`

เอกสารนี้ตั้งใจให้เป็น operational memory ของโปรเจกต์เพื่อย้อนดูเหตุผลการออกแบบและการตัดสินใจเชิงวิศวกรรมในภายหลัง

---

## 15) อัปเดตใหญ่ช่วงล่าสุด: จาก research -> production handoff (RL-first)

ช่วงล่าสุดมีการปิดงานเชิงระบบแบบครบปลายทาง โดยขยายจาก "โมเดลดี" ไปสู่ "ระบบใช้งานจริงทุกวัน"

### 15.1 ฝั่ง `stock-rl-research`: publisher + release automation

เพิ่ม `scripts/publish_rl_live_signals.py` เพื่อทำงานต่อไปนี้ในสคริปต์เดียว:
- โหลดโมเดล RL (`SAC`/`PPO`)
- สร้าง deterministic inference snapshot
- แปลงน้ำหนักพอร์ตเป็นสัญญาณ `BUY/WATCH/AVOID`
- เขียน `rl_live_signals.parquet`
- รองรับอัปโหลดขึ้น GCS โดยตรง
- เติมคอลัมน์ `price` ล่าสุดต่อ ticker สำหรับ downstream sizing

ผลที่ได้:
- ฝั่ง `stock-tracker` สามารถใช้สัญญาณ RL เพื่อคำนวณ order size ได้จริง (ไม่ติด `order_count=0` จากการไม่มีราคา)

---

### 15.2 ฝั่ง `stock-tracker`: รองรับ RL source แบบ production-safe

อัปเดต `scripts/run_paper_bot_job.py`:
- เพิ่ม `signal_source` หลายโหมด: `legacy | rl_shadow | rl_live`
- รองรับดึงไฟล์ RL จาก GCS อัตโนมัติเมื่อ local ไม่มี
- เพิ่ม hard guard: `rl_shadow` ห้าม route ไป broker
- แยก state/report/history ต่อ source (`paper_bot_*`, `rl_live_*`, `rl_shadow_*`)
- เพิ่ม metadata ลง run payload (`signal_source`, `signal_provider`, `gcs_sync_*`)

อัปเดต workflow `paper_bot_weekday`:
- default `SIGNAL_SOURCE` เป็น `rl_live`
- ส่ง `--signal-source` เข้า script ชัดเจน

---

### 15.3 แก้ปัญหา cross-platform ที่เจอจริง

กรณี Windows พบว่าเรียก `gcloud` ผ่าน subprocess บางรอบล้มด้วย `WinError 2`

แก้โดย:
- resolve binary แบบ `gcloud.cmd` ก่อน แล้วค่อย fallback `gcloud`
- ใช้ logic เดียวกันทั้งฝั่ง pull signal (`stock-tracker`) และ publish (`stock-rl-research`)

ผล:
- ลด false-failure จาก path resolution บน Windows

---

### 15.4 ปัญหา freshness ของ RL signal และวิธีแก้

ปัญหา:
- RL signal ที่ publish จากชุดข้อมูลย้อนหลังมี `date` เก่า
- bot ตีว่า `signals_stale` แม้ pipeline โดยรวมถูกต้อง

วิธีแก้:
- เพิ่มการ align วันที่ของ RL signal ให้ยึด market date ล่าสุดจาก daily pipeline (`watchlist_signals.parquet`)
- ปรับ stale guard ให้ถือว่า fresh เมื่อ RL date เท่ากับ daily market date

ผล:
- ผ่าน freshness guard แบบไม่หลอกระบบ
- สอดคล้องกับ cadence ข้อมูลจริงของตลาด

---

### 15.5 เปลี่ยน owner ของ daily RL publish ไป `stock-tracker` (Single Ops Home)

เดิมเพิ่ม workflow auto-publish ไว้ฝั่ง `stock-rl-research` แต่มีข้อจำกัดเรื่อง secret/ops ownership

ตัดสินใจย้าย owner ไป `stock-tracker` ทั้งหมด:
- สร้าง `scripts/refresh_rl_live_signals.py` ใน `stock-tracker`
  - อ่าน base RL signal
  - refresh `date` ให้เป็น daily market date ล่าสุด
  - refresh `price` ล่าสุดจาก `stock_prices`
  - เขียน `rl_live_signals.parquet`
- สร้าง workflow `stock-tracker/.github/workflows/rl_live_signal_publish.yml`
  - schedule รายวัน
  - manual dispatch ได้
  - ใช้ `ubuntu-latest` (ไม่พึ่ง self-hosted runner)
  - แจ้งเตือน Discord แยก channel RL (`DISCORD_WEBHOOK_RL`)

required settings ใหม่ฝั่ง `stock-tracker`:
- Variable: `RL_LIVE_BASE_SIGNALS_GCS_URI`
- Secret: `GCP_SA_KEY`, `DISCORD_WEBHOOK_RL`

---

### 15.6 Production candidate selection (equity RL)

ทำ mini-seed + backfill Sharpe อย่างเป็นระบบ:
- runs: `race_aggressive_s11_200k`, `s22_200k`, `s33_200k`
- backfill 100/300/500 episodes

ข้อสรุปเชิงใช้งาน:
- `s11` เด่นสุดด้าน risk-adjusted ในรอบ 500 episodes
- เลือก:
  - primary: `race_aggressive_s11_200k`
  - backup: `race_aggressive_s22_200k`

ทำ freeze แยก primary/backup และแยกไฟล์ model ชัดเจนเพื่อลด human error:
- `v4_rl_prod_primary.yaml`
- `v4_rl_prod_backup.yaml`
- `race_aggressive_s11_200k_final.zip`
- `race_aggressive_s22_200k_final.zip`

พร้อมอัป backup artifacts ขึ้น GCS แบบติดวันที่เพื่อ rollback ได้ง่าย

---

### 15.7 ปรับ `retrain_release.py` ให้กันพลาดเรื่องข้อมูล

เพิ่ม pre-step `sync_data.py` เป็น default ใน `scripts/retrain_release.py`
- ลำดับใหม่: `sync -> evaluate -> backfill -> freeze -> publish`
- ลดโอกาสลืม sync ก่อน retrain รอบใหม่
- เพิ่ม `--skip-sync` เฉพาะกรณีที่ sync มาแล้ว

---

### 15.8 เริ่มเฟส BTC RL อย่างเป็นระบบ

แก้ config BTC ให้ชี้ไฟล์จริง:
- `features_path: data/features/btc_ml_features.parquet`

เพิ่ม BTC data เข้า `sync_data.py`:
- `btc_ml_features.parquet`
- `btc_prices.parquet`
- `btc_watchlist_signals.parquet`

เพิ่ม BTC profile configs ครบทั้ง 200k และ 1M:
- env: `btc_safe / btc_balanced / btc_aggressive`
- rl: `btc_safe / btc_balanced / btc_aggressive`
- rl 1M: `btc_*_1m`

roadmap ที่ตกลง:
1) run 1M cross-profile เพื่อเลือก winner
2) backfill Sharpe 100-500 eps เพื่อคัด profile
3) run winner แบบ 200k x 3 seeds เพื่อตรวจ dispersion
4) backfill 100-500 eps ซ้ำเพื่อยืนยัน stability

---

## 16) สถานะพร้อมใช้งาน (คืนนี้)

เชิงระบบ:
- RL live signal publish รายวันทำงานอัตโนมัติแล้ว
- Discord card สำหรับ RL flow อยู่ในรูปแบบอ่านง่ายแบบเดียวกับ flow production อื่น
- paper bot ฝั่ง production รองรับ `rl_live` เต็มรูปแบบ

เชิง model ops:
- equity RL มี primary/backup ชัดเจน
- มี frozen artifacts + dated backups ครบ
- มี release script ที่บังคับ sync ก่อนรัน

เชิง roadmap:
- พร้อมเริ่ม BTC RL experiment ตามแผน 1M-first + seed-stability phase ถัดไป
