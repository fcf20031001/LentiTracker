# FLAME2020 学生 Tracker — 训练完成报告

## 1. 训练时长
交付组（224）训练 **0.50 小时**（1789 秒）；A/B 两组合计 **2.31 小时**。每 epoch 137–166 秒。

## 2. epoch 数
两组各训 **12 个 epoch**；交付权重取第 **6 个 epoch**。
  
  ⚠️ **不是按 val 选的**：val canonical/all 到最后还在降（第 12 个 epoch 最低），但 cross-dev/INSTA 误差从第 6 个 epoch 起就反弹了，所以 epoch 是按 **cross-dev/INSTA canonical/all** 选的（见下方逐 epoch 曲线）。按 val 选会得到一个跨域更差的模型。

## 3. 如何训练
- **数据**：教师标签 62,420 帧 / 423 身份；切分 train 49,414 帧、val 5,053 帧、跨数据集(INSTA) 7,953 帧。
- **输入**：224×224 MediaPipe 2.5× 裁剪图，只做 `/255`（不加 ImageNet 归一化，与 SMIRK 一致）。
- **模型**：MobileNetV3-Large 主干（timm `tf_mobilenetv3_large_minimal_100`, features_only）接轻量多头，**1,552,470 参数**，输出 126 维（exp100 / jaw6 / eyes12 / eyelids2 / 头姿 delta 3 / 平移 3）。
- **初始化**：主干从 SMIRK 权重迁移，276/276 张量严格匹配；SMIRK 的 50 维表情头丢弃。
- **损失**：参数 Huber(1.0) + 旋转测地(0.5) + canonical 顶点几何(0.2) + 眼睑(0.2) + 平移(0.2)。
- **身份形状**：`sequence_mean`，不进网络，按身份缓存。
- **优化**：AdamW，lr 2e-4，1000 步内 backbone 冻结预热后解冻，grad clip 5.0。

## 4. 模型 track 速度 / 5. FPS
- **默认部署值：batch=1 墙钟 P50 4.25 ms → 235.5 FPS**（P95 4.31 ms）；纯 GPU kernel P50 4.221 ms。
- 训练 batch=128 时吞吐 **2067.9 img/s**。
- `torch.compile` 后 batch=1 墙钟 → 2123.8 FPS（**加速上限，不是默认部署 FPS**）。
- **口径**：以上只统计**网络前向（network forward only）**，不含 MediaPipe 检测、图像读取、裁剪与后处理。

## 6. 精度
- ⚠️ **术语**：INSTA 这一列在下方一律写成 **cross-dev/INSTA**，因为它被用来选 epoch，**不是独立测试集**（详见文末口径说明）。
- **val canonical/all：0.5324 mm**；face 0.7979 mm；eye_region 0.4020 mm；**lips 1.9195 mm**。
- **cross-dev/INSTA canonical/all：0.5867 mm**（lips 1.8459 mm）。
- 头姿 4.85°；jaw 3.01°；eyes 4.95°；平移 0.0595 m。
- 换用 MICA 注册形状后：val 0.5350 mm / cross-dev 0.5888 mm。

- **cross-dev 验收目标（≤0.65 mm）：已达成** —— 224 0.5867 mm，512 0.6092 mm。

## 7. 完成度
**100.0%**（checkpoint_exists: ✓；speed_measured: ✓；full_eval_done: ✓；final_report_json: ✓；final_report_md: ✓；shape_protocol_verified: ✓；cross_identity_sweep_json: ✓；cross_loo_epoch_json: ✓；failure_cases_cross_top32: ✓）

---

## 交付物

- **模型权重**：`/mnt/sdb6/pzy/lentitracker/model/ckpt/res224_seqmean_e12/epoch_05.pt`（另有该组每个 epoch 的 checkpoint）
- 报告：`ckpt/final_report.json` / `ckpt/final_report.md`
- 分层统计：`ckpt/strata_report.json`（frontal / medium / extreme 三档）
- 速度原始数据：`ckpt/bench_res224_final224.json`

## 必须一起读的口径说明

- **INSTA 被用作 cross-dev，不是独立测试集**：本轮的 epoch 是用 INSTA 上的 canonical/all 选的，所以 0.5867 mm 是「用于选点的 cross-dev 分数」，**不是无偏的独立泛化成绩**。当前没有独立于模型选择之外的最终 test 集，因此这个模型是工程交付候选，而不是严格意义上的 benchmark test winner。
- 官方 NeRSemble L1 尚未提交：L1 只能在 kaldir.vc.cit.tum.de/nersemble_benchmark 上算，Metrical-Tracker 不在榜上；本报告的 mm 指标全部是本地 canonical / shape-source 指标。
- canonical 指标在预测与 GT 之间共用同一个 identity shape，因此它衡量的是表情/姿态几何，不衡量注册（registration）形状误差；MICA 一列是唯一带部署形状口径的数字。
- 教师配置 fps=1，帧与帧之间没有可靠时序，因此本阶段没有任何 motion / temporal 监督。
- 速度口径：**只统计网络前向（network forward only）**，不含 MediaPipe 检测、图像读取、裁剪与后处理。`torch.compile` 那一行是加速后的上限值，**不是默认部署 FPS**；默认交付 FPS 用 batch=1 的墙钟 P50。

### 训练过程健康度（non-finite / OOM / crash）

| 训练日志 | non-finite batch | 占比 | OOM | Traceback | 判定 |
|---|---|---|---|---|---|
| train_224_seqmean_e12 | 0 | 0.00000 | 0 | 0 | D3 normal |
| train_512_seqmean_e12 | 0 | 0.00000 | 0 | 0 | D3 normal |

阈值：0 次 = 正常；`0 < x ≤ 0.1%` 步数 = 保留但记录；`> 0.1%`、连续两个 batch、或 checkpoint 参数含 NaN/Inf = 该 checkpoint 作废。

### 逐 epoch 的 val 与跨数据集曲线（epoch 是在 cross 这条上选的）

| epoch | 224 val | 224 cross | 512 val | 512 cross |
|---|---|---|---|---|
| 1 | 0.7024 | 0.7232 | 0.7244 | 0.9047 |
| 2 | 0.5793 | 0.6852 | 0.6388 | 0.6689 |
| 3 | 0.5537 | 0.6803 | 0.5662 | 0.6828 |
| 4 | 0.5454 | 0.6307 | 0.5398 | 0.6691 |
| 5 | 0.5326 | 0.5925 | 0.5334 | 0.6646 |
| 6 | 0.5324 | 0.5867 | 0.5365 | 0.6297 |
| 7 | 0.5291 | 0.6158 | 0.5357 | 0.6723 |
| 8 | 0.5295 | 0.5997 | 0.5213 | 0.6544 |
| 9 | 0.5316 | 0.6217 | 0.5288 | 0.6092 |
| 10 | 0.5350 | 0.6215 | 0.5208 | 0.6525 |
| 11 | 0.5267 | 0.6412 | 0.5131 | 0.6559 |
| 12 | 0.5260 | 0.6653 | 0.5196 | 0.6658 |

- 选点依据：test_cross canonical/all (mean over the 7,953 INSTA frames), because val canonical/all keeps improving past the point where cross-dataset error starts rising
- res=224：选定第 6 个 epoch（cross 0.5867 mm）；按 val 会选第 12 个（cross 0.6653 mm）
- res=512：选定第 9 个 epoch（cross 0.6092 mm）；按 val 会选第 12 个（cross 0.6658 mm）
- 旧 4-epoch 224 基线复测（用当前代码重跑，不是抄旧报告）：res224_last_pt = 0.6224 mm；res224_epoch_03_pt = 0.6224 mm

### cross-dev/INSTA 的身份级分解与 leave-one-identity-out

INSTA 只有 3 个身份，聚合数字可能被单个身份带偏，所以必须拆开看。

| 模型 | 身份 | 帧数 | all (mm) | lips (mm) | eye_region (mm) | head (°) | trans (m) |
|---|---|---|---|---|---|---|---|
| **224 第 6 个 epoch** | nf_01 | 3257 | 0.5483 | 1.7580 | 0.3872 | 4.72 | 0.0820 |
|  | nf_03 | 3196 | 0.6422 | 1.9111 | 0.4074 | 5.08 | 0.0274 |
|  | person_0004 | 1500 | 0.5516 | 1.8979 | 0.3963 | 4.65 | 0.0306 |
|  | ALL | 7953 | 0.5867 | 1.8459 | 0.3970 | 4.85 | 0.0504 |
| **512 第 9 个 epoch** | nf_01 | 3257 | 0.6023 | 1.8794 | 0.4114 | 3.50 | 0.1383 |
|  | nf_03 | 3196 | 0.6645 | 2.1379 | 0.3672 | 5.85 | 0.1025 |
|  | person_0004 | 1500 | 0.5062 | 1.5499 | 0.3286 | 6.47 | 0.0873 |
|  | ALL | 7953 | 0.6092 | 1.9212 | 0.3780 | 5.00 | 0.1143 |

**3-fold leave-one-identity-out**（每折用另外两个身份选 epoch，在被留出的身份上评分）：

| 留出身份 | 224 选中 epoch | 224 留出 all (mm) | 512 选中 epoch | 512 留出 all (mm) | 该折胜者 |
|---|---|---|---|---|---|
| nf_01 | 5 | 0.5593 | 9 | 0.6023 | 224 |
| nf_03 | 5 | 0.6541 | 9 | 0.6645 | 224 |
| person_0004 | 6 | 0.5516 | 9 | 0.5062 | 512 |

- 224 赢 **2/3** 折；审计有效性：通过。
- 按 D3：224 在 ≥2 折中胜出 ⇒ **继续交付 224**。

- 阶段 B 未触发：lips val=1.9194969888681928, cross=1.845921560627921 — the instruction requires both > 2.0 mm before spending compute on the region experiment

- 与旧 4-epoch 224 基线对比：跨数据集 0.6224 → 0.5867 mm（Δ -0.0357）；D9 未触发。

### 选择依据（决策规则）

- D6 fired: 224 test_cross 0.5867 mm is better by 0.0225 mm than 512's 0.6092 mm, and 224's batch-1 wall FPS 235.5 >= 180

### 本阶段实际触发的规则

- **D6**：val lips=1.9194969888681928 cross lips=1.845921560627921 (not both > 2.0 mm) → do not run the region fine-tune; keep the clean baseline

---

## 附：口径补充（逐轴 L1 vs 欧氏顶点距离）

本报告正文里的 `canonical_mm/*` 是**逐轴 L1 均值**（对 x/y/z 三个分量各取 |Δ| 再对顶点平均），
**不是** 3D 人脸论文常用的**欧氏顶点距离** ‖Δ‖。对近似各向同性的误差两者相差约 2 倍
（理论 2.00，实测 2.03–2.08）。两个口径**都是对的**，但必须写明是哪一个，否则会差一倍被误读。

| 口径 | val 224 | val 512 | cross-dev 224 | cross-dev 512 |
|---|---|---|---|---|
| 逐轴 L1（正文数字） | 0.5324 | 0.5518 | 0.5867 | 0.6092 |
| 欧氏顶点距离 | 1.1077 | 1.1464 | 1.1956 | 1.2395 |
| 比值（欧氏 / L1） | 2.0807 | 2.0776 | 2.0380 | 2.0347 |
| lips 逐轴 L1 | 1.9195 | 2.0174 | 1.8459 | 1.9212 |
| lips 欧氏 | 3.9390 | 4.1537 | 3.6370 | 3.7854 |

**跟外部（论文/别人）比数字前先对齐口径。** 原始数据 `ckpt/metric_calibers.json`，
复现脚本 `metric_calibers.py`。

### 均值被「裁剪丢脸」的帧拖累（数据侧，不是模型侧）

教师用**序列第 0 帧**的 2.5× 框裁整段，主体移动大时后面的帧人脸会跑出裁剪框
（最差 val 帧 `310/HAIR f4` 的图里基本只有头发和额头，欧氏 6.23 mm，模型没有信息可用）。

| 集合 | 模型 | 欧氏均值 | 含脸帧 | 裁剪丢脸帧 | 丢脸帧占比 | >2mm 帧占比 |
|---|---|---|---|---|---|---|
| val | 224 | 1.1077 | 1.0018 | 1.5120 | 20.8% | 7.86% |
| val | 512 | 1.1464 | 1.0468 | 1.5268 | 20.8% | 6.33% |
| cross-dev | 224 | 1.1956 | 1.1307 | 1.3003 | 38.3% | 1.23% |
| cross-dev | 512 | 1.2395 | 1.1830 | 1.3305 | 38.3% | 1.23% |

- val 的 `>2mm` 帧占 7.9%，cross-dev 只占 1.2% ⇒ val 的重尾几乎全在裁剪丢脸的帧上；
- val 上最差的 4 个序列**全部出自同一身份 183**、每个只有 3–5 帧 ⇒ 小序列噪声，不是系统性缺陷；
- **只看含脸帧**：224 的 val 欧氏 **1.0018 mm**、
  cross-dev **1.1307 mm**。

**误差集中在嘴唇与眼部**（逐顶点热力图 `ckpt/viz_three_way/error_map_*.png` 一眼可见），
额头/脸颊接近 0：lips 欧氏约为全脸均值的 3.2 倍。

原始数据 `ckpt/diag_error_concentration.json`，复现脚本 `diag_error_concentration.py`。

### 三方可视化

`ckpt/viz_three_way/`：红环 = 教师 metrical-tracker(GT)、绿点 = 我们的 224、蓝点 = 我们的 512，
外加嘴部 ×4 放大与逐顶点误差热力图。注意 **0.9–1.5 px 的误差在这个尺度上肉眼无法区分**，
三色几乎处处重合本身就是结论。

*（本段由 `patch_report_calibers.py` 于 2026-09-26 15:21 追加；
正文原有数字一个字未改，原件备份在 `ckpt/backup_report_pre_caliber/`。）*
