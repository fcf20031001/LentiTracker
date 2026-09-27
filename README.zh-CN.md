# LentiTracker（中文说明）

**一个 155 万参数、可实时运行的 FLAME2020 人脸 tracker，从 Metrical Photometric Tracker 蒸馏而来。**

LentiTracker 是裸眼 3D 显示链路里的人脸追踪前端：从单张 RGB 图回归出**米制**的 FLAME2020
头部几何，在笔记本 GPU 上约 **5 ms/帧**，这样才能塞进 60 FPS 的实时视图合成回路。

教师是 [Metrical Photometric Tracker](https://github.com/Zielon/metrical-tracker)（ECCV 2022）——
**~10 s/帧**的逐序列测试时优化；学生是 MobileNetV3-Large 主干 + 轻量多头，
**推理期不做任何优化，一次前向出结果**。

> 英文版（更详细）见 [`README.md`](README.md)。

---

## 1. 核心数字

| | 224 接口（**交付**） | 512 接口（A/B 对照） |
|---|---|---|
| 参数量 | **1,552,470** | 1,552,470 |
| 网络前向 batch=1 | **4.25 ms → 235 FPS**（服务器 RTX 4060 Ti）<br>5.85 ms → 159 img/s（本机 4070 Laptop） | 5.08 ms → 176 img/s |
| **端到端（冻结框）** | **12.0 ms → 83 FPS** | 15.8 ms → 63 FPS |
| **端到端（逐帧重新检测）** | 946 ms → **1.1 FPS** | 940 ms → 1.1 FPS |
| val canonical/all（逐轴 L1） | **0.5324 mm** | 0.5518 mm |
| 跨数据集 canonical/all（逐轴 L1） | **0.5867 mm** | 0.6092 mm |
| 权重文件 | 18.9 MB | 18.9 MB |

⚠️ **"速度"有三个不同口径，差两个数量级**，引用前请先看 §4。
⚠️ **"mm 误差"有两个口径，差约 2 倍**，引用前请先看 §5。

---

## 2. 架构

```
timm  tf_mobilenetv3_large_minimal_100   features_only=True
      1.413 M 参数，特征图 (B, 960, H/32, W/32)

adaptive_avg_pool2d → Linear(960,128) + ReLU

        ├─ exp        100   FLAME 表情系数
        ├─ jaw          6   原始 6D 旋转
        ├─ eyes        12   两组原始 6D 旋转
        ├─ eyelids      2   原始
        ├─ head_rot     3   相对 R_base 的轴角增量（rad）
        └─ head_trans   3   相机系头部位置（米）
                                            合计 126 维
```

- **1,552,470 参数**，其中 1.41 M 是主干；磁盘上 **18.9 MB**。
- 主干从 **SMIRK** 的表情编码器初始化，**276/276 张量 `strict=True` 全部加载**；
  SMIRK 自带的 50 维表情头被丢弃（参数空间不同）。
- 输入只做 `/255`，**不做 ImageNet 归一化**（与 SMIRK、与教师标签一致）。
- `code/flame.py` 自带 canonical-space FLAME2020 解码器（LBS + 眼睑），
  不依赖任何渲染器即可把输出变成 5023 顶点网格。

### 两个刻意的偏离（都验证过不损精度）

1. **不直接回归教师的 `camera_R` 6 维向量**。那是**未归一化**的 6D 旋转，模长会飘到 ±21，
   必须先转成旋转矩阵；学生预测的是相对数据集基准旋转 `R_base` 的**轴角增量**。
   直接回归那 6 个数是这个任务翻车的经典方式。
2. **身份形状不进网络**。它是逐身份的常量，部署时由配准（如 MICA）提供；
   让网络从单帧预测只会引入噪声。用 `--shape mean | row:N | npy:<file>` 外部传入。

---

## 3. 训练

| | |
|---|---|
| 教师标签 | 62,420 帧 / 423 身份 |
| 切分 | 49,414 训练 / 5,053 val / 7,953 跨数据集（**INSTA**，3 个未见身份） |
| 输入 | 224²（或 512²）FAN-68 `get_bbox` 裁剪，只做 `/255` |
| 初始化 | 主干 ← SMIRK，各头 ← 小标准差高斯 |
| 损失 | 参数 Huber(1.0) + 旋转测地(0.5) + canonical 顶点几何(0.2) + 眼睑(0.2) + 平移(0.2) |
| 优化 | AdamW，lr 2e-4，前 1000 步冻结主干后解冻，grad clip 5.0 |
| 时长 | 224 单臂 **0.50 h**；两臂合计 **2.31 h**；每 epoch 137–166 s |
| 健康度 | 两臂均 0 non-finite / 0 OOM / 0 crash |

### epoch 是**按跨数据集选的，不是按 val**

| epoch | 224 val | **224 cross** | 512 val | 512 cross |
|---|---|---|---|---|
| 5 | 0.5326 | 0.5925 | 0.5334 | 0.6646 |
| **6** | 0.5324 | **0.5867** ← 交付 | 0.5365 | 0.6297 |
| 8 | 0.5295 | 0.5997 | 0.5213 | 0.6544 |
| 9 | 0.5316 | 0.6217 | 0.5288 | **0.6092** ← 512 臂 |
| 11 | 0.5267 | 0.6412 | 0.5131 | 0.6559 |
| 12 | **0.5260** | 0.6653 | **0.5196** | 0.6658 |

val 一路降到第 12 个 epoch，但跨数据集误差在第 6 个 epoch 触底后反弹 **+0.078 mm**。
**按 val 选会主动交付一个跨域更差的模型。**

> ⚠️ **必须说清楚**：INSTA 参与了 epoch 选择，所以 0.5867 mm 是
> **"用于选点的 cross-dev 分数"**，**不是无偏的独立测试成绩**。
> 为此做了 3 折 leave-one-identity-out 审计（用 2 个身份选 epoch，在第 3 个上评分），
> 224 赢 2/3 折 —— 这是交付 224 的依据。

---

## 4. 速度：三个口径，别混着引用

### (a) 只算网络前向 —— 学术口径

| 机器 | 输入 | batch | P50 | 吞吐 |
|---|---|---|---|---|
| 服务器 RTX 4060 Ti | 224 | 1 | **4.25 ms** | **235.5 FPS**（P95 4.31 ms） |
| 服务器 RTX 4060 Ti | 224 | 128 | — | **2,067.9 img/s** |
| 本机 RTX 4070 Laptop | 224 | 1 | 5.85 ms | 158.6 img/s |
| 本机 RTX 4070 Laptop | 224 | 128 | 77.1 ms | 1,660 img/s |
| 本机 RTX 4070 Laptop | 512 | 1 | 5.08 ms | 175.7 img/s |
| 本机 RTX 4070 Laptop | 512 | 64 | 208.1 ms | 307.2 img/s |

不含检测、读图、裁剪、FLAME 解码。`torch.compile` 把 batch=1 推到 2,124 FPS ——
那是**上限值，不是部署值**。
batch=1 时 224 和 512 的耗时几乎一样：墙钟被 CPU 侧 kernel 下发支配。

### (b) 端到端，冻结框 —— 我们实际使用的部署口径

| 输入 | P50 | FPS |
|---|---|---|
| 224 | **12.00 ms** | **83.4** |
| 512 | 15.81 ms | 63.2 |

第 0 帧检测一次，整段沿用。**这不是取巧：教师自己的协议就是这样**（`keyframes: [0]`），
所以精度也是在这个口径下验证的。

### (c) 端到端，逐帧重新检测 —— 真实直播口径

**946 ms/帧 → 1.1 FPS**（2200×3208）。

**瓶颈是检测器，不是网络，差约 80 倍。** 2200×3208 上一帧 FAN 检测约 0.95 s，
其中 SFD 占 675 ms，而且 SFD 在这段素材上返回 **7 个候选脸**，
68 点网络对 7 个全跑一遍（约 40 ms × 7）。学生网络只占其中 5–8 ms。

两条捷径**实测后否决**：

- **降采样检测**：0.5× 快 4.9 倍，但 `get_bbox` 取 68 点的 `max(half_w, half_h)`，
  对个别点极敏感，框会大 **+18%**；即使重新标定 `bb_scale`，与教师裁剪的 NCC
  最好也只到 0.847（原生是 **0.9747**），超出学生的容忍范围。
- **复用 SFD 的候选框**：把某个盒喂回 `get_landmarks_from_image(detected_faces=[box])`
  只要 55 ms，但两条路的候选排序不一致（得到的 68 点差 667 px），**排序问题查清前不可用**。

折中方案（每 N 帧重检测一次）未实现。

---

## 5. 精度

> ⚠️ **两个口径差约 2 倍，下表用的是逐轴 L1。**
> `canonical_mm/*` = 对每个顶点取 `(|Δx|+|Δy|+|Δz|)/3` 再平均；
> 论文常用的**欧氏顶点距离** `‖Δ‖` 对近似各向同性误差约大 2 倍（实测比值 2.03–2.08）。
> 两个都对，但**必须写明用哪一个**，否则会被读成差一倍。

| | **224（交付，epoch 6）** | 512（epoch 9） |
|---|---|---|
| val canonical/all（逐轴 L1） | **0.5324 mm** | 0.5518 mm |
| val（欧氏） | 1.1077 mm | 1.1464 mm |
| 跨数据集 canonical/all（逐轴 L1） | **0.5867 mm** | 0.6092 mm |
| 跨数据集（欧氏） | 1.1956 mm | 1.2395 mm |
| 跨数据集 lips（逐轴 L1） | 1.8459 mm | 1.9212 mm |
| 跨数据集 eye_region（逐轴 L1） | 0.3970 mm | 0.3780 mm |
| 跨数据集 头姿 | 4.85° | 5.00° |
| 跨数据集 平移 | 0.0504 m | 0.1143 m |

**误差集中在嘴唇和眼部**（lips 欧氏约为全脸均值的 3.2 倍），额头/脸颊接近 0。

**两条必须一起读的说明：**

1. **官方 NeRSemble benchmark 的 L1 未提交**。Metrical Photometric Tracker 不在那个榜上，
   所以教师和学生都没有可对外比较的数字，以上全部是**本地指标**。
2. **均值有一部分是数据问题，不是模型问题**。教师用**第 0 帧**的 2.5× 框裁整段序列，
   主体移动时后面的帧人脸会跑出裁剪框：val 有 **20.8%**、跨数据集有 **38.3%** 的帧部分出框
   （最差时框里只有头发和额头，模型没有信息可用）。**只看人脸完整的帧**：

   | | 224 欧氏（全部帧） | 224 欧氏（人脸完整帧） |
   |---|---|---|
   | val | 1.1077 mm | **1.0018 mm** |
   | 跨数据集 | 1.1956 mm | **1.1307 mm** |

### 224 vs 512 的结论

512 训练算力是 224 的 **3.4 倍**、batch=1 部署吞吐低 **5.4 倍**，而且**没有赢**：
512 最好的 epoch 跨数据集 0.6092 mm，输给 224 的 0.5867 mm。
把 512 图喂给在 224 上学到特征的预训练主干，特征退化带来的损失大于多出来的像素带来的收益。

---

## 6. 安装

```bash
git clone https://github.com/<you>/LentiTracker.git
cd LentiTracker

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python scripts/download_assets.py --check     # 检查需要的资产，并打印下载地址
```

> **首次运行会自动下载约 185 MB**：FAN/SFD 检测器权重（`2DFAN4-*.pth.tar`、`s3fd-*.pth`）
> 会落到 `torch_home/`。该目录不进仓库，所以新克隆的仓库会拉一次；
> 离线机器请事先把这个目录拷进去。

## 7. 必须自己下载的资产（**没有随仓库分发**）

| 文件 | 来源 |
|---|---|
| `assets/flame2020/generic_model.pkl` | <https://flame.is.tue.mpg.de/> → FLAME 2020 |
| `assets/flame2020/FLAME_masks.pkl` | 同上 |
| `assets/flame2020/{l,r}_eyelid.npy` | <https://github.com/Zielon/metrical-tracker> → `flame/blendshapes/` |

只要有 `generic_model.pkl` 就能**跑**；masks 只有 `code/eval.py` 的区域指标需要；
眼睑 blendshape 影响解码网格的上下眼睑。

眼睑 blendshape 也接受它原来的位置 `third_party/metrical-tracker/flame/blendshapes/`
（如果你已经 clone 了 metrical-tracker），该位置优先级更高。

**原因**：FLAME 与 Metrical Photometric Tracker 都是**非商业科研许可、禁止再分发**，
详见 [`NOTICE.md`](NOTICE.md)。同理，**本仓库不分发任何数据集帧**（都是真人影像），
所以也没有示例视频/图片，请把自己的素材通过 `--input` 传进去。

---

## 8. 两种接口的运行方式

两种接口是**同一份代码**，只差加载哪个 checkpoint。

```bash
# 224 接口 —— 交付模型
python run_tracker.py --res 224 --input /path/to/your_video.mp4 --out out224

# 512 接口 —— A/B 对照臂
python run_tracker.py --res 512 --input /path/to/your_video.mp4 --out out512

# 图片文件夹 / 单张图
python run_tracker.py --res 224 --input /path/to/frames/ --out outdir
python run_tracker.py --res 224 --input /path/to/frame.png

# 摄像头
python run_tracker.py --res 224 --input 0 --out outcam

# 只测网络速度
python run_tracker.py --res 224 --bench
python run_tracker.py --res 512 --bench --bench-batches 1 64
```

`--input` 支持**单张图 / 图片文件夹 / 视频 / 摄像头序号**。
仓库里**没有示例素材**，请传自己的视频（原因见 §7 与 `NOTICE.md` §4 最后一行）。

### 输出（`--out DIR`）

| 文件 | 内容 |
|---|---|
| `tracks.jsonl` | 每帧一行：`exp` `jaw6` `eyes6` `eyelids` `head_rot` `head_R` `head_trans`(米) `yaw/pitch/roll_deg` `verts`(5023×3, 米) `bbox` `timings` |
| `overlay.mp4` | 可视化：绿框=裁剪框、红点=FAN-68、右侧=canonical FLAME 线框、HUD=角度与耗时 |
| `summary.json` | 本次耗时统计（`detect_ms` / `net_ms` / `flame_ms` / `end2end_ms` 及对应 FPS） |

加 `--no-verts` 可跳过 FLAME 解码（省约 2.3 ms/帧）。

### 常用开关

| 开关 | 含义 |
|---|---|
| `--bbox first`（默认） | 检测一次后冻结框 —— **教师的协议** |
| `--bbox per-frame` | 每帧重新检测 —— 用之前先看 §4(c) |
| `--bbox-scale 2.40`（默认） | 裁剪缩放，已按教师裁剪标定（见 §9） |
| `--shape mean \| row:N \| npy:FILE` | 身份形状来源 |
| `--detector fan \| mediapipe` | FAN 是教师的检测器；mediapipe 只适合快速预览（框大 1.35–1.88 倍） |
| `--fast` | 打开 cuDNN autotune + TF32（更快，但不再逐位可复现） |

### 集成进主程序（Python API）

```python
from run_tracker import Tracker

tk = Tracker(224)                  # 或 512；只加载一次
res = tk.track_bgr(frame_bgr)      # HxWx3 uint8，OpenCV BGR
if res["detected"]:
    res["verts"]        # (5023, 3) canonical FLAME 顶点，米
    res["head_R"]       # (3, 3) 相机系头姿旋转
    res["head_trans"]   # (3,) 米
    res["yaw_deg"], res["pitch_deg"], res["roll_deg"]
    res["crop512"]      # 教师口径的 512² 裁剪，可直接回显
```

`Tracker` 是"初始化一次、逐帧调用"。传 `lmks=` 可复用上一帧的 68 点跳过检测
（`--bbox first` 就是这么做的）。

---

## 9. 两处必须知道的本机校准

**a) `bb_scale` 要用 2.40，不是教师配置里的 2.5。**
同样的检测器跑同样的帧，FAN 的 68 点跨度比生成数据集时宽约 4%，导致框大 4.2%。
用**教师自己交付的 512² 裁剪**做参考，扫 `bb_scale` 对 NCC 打分（`tools/sweep_bbox_scale.py`）：

| `bb_scale` | 2.30 | 2.35 | **2.40** | 2.45 | 2.50 |
|---|---|---|---|---|---|
| 与教师裁剪的 NCC | 0.850 | 0.933 | **0.9747** | 0.905 | 0.829 |

峰值干净单峰，2.40 已设为默认；`--bbox-scale 2.5` 可复现教师字面值。
训练时的框抖动范围是 `uniform(0.90, 1.00)`，两个值都在容忍范围内，2.40 只是更贴训练分布。

**b) 检测不能在缩小的图上做**（见 §4(c)）。

### 数值可复现性

`run_tracker.py` 默认 `set_reproducible(True)`：关 cuDNN autotune、关 TF32。
原因很具体 —— `timm` 和 `face_alignment` 会顺手把 `cudnn.benchmark` 打开，
而 autotune 的选核随进程走，**同一个输入在不同进程里最后几位不一样**（顶点差 1.4e-5 m）。
打开开关后三个进程逐位相同，代价在 batch=1 上是噪声（4.47 ms vs 4.85 ms）。
需要 autotune 就加 `--fast`。

这也让"搬到新机器"变得可核查：`tools/verify_vs_server.py` 把教师自己的裁剪
喂进两台机器，与服务器存的输出逐项比 —— 224 顶点差 **0.007 mm**、512 **0.024 mm**，
占 0.53 mm 精度指标的 4.5%，来源已定位为**两台机器选了不同的 cuDNN 内核**，不是逻辑差异。

---

## 10. 已知限制

1. **检测器是唯一真正的瓶颈**（2200×3208 上 0.95 s/帧）。
2. **没有时序模型**：教师配置 `fps: 1`，帧之间没有可靠时序，也就没有 motion 监督；
   学生是纯单帧，直播时会有抖动。
3. **精度集中在嘴唇和眼部**（见 §5）。
4. **身份形状必须外部提供**，且不由网络预测（换 shape 来源只动 0.001–0.002 mm）。
5. **仅限非商业科研使用** —— 见 [`NOTICE.md`](NOTICE.md)。

---

## 11. 许可与引用

**源代码 MIT**；**模型权重仅限非商业科研使用**（监督信号来自非商业教师、落在 FLAME 参数空间）。
使用前请读 [`NOTICE.md`](NOTICE.md)。

如果这个项目对你有帮助，请一并引用上游工作：Metrical Photometric Tracker（MICA, ECCV 2022）、
FLAME（SIGGRAPH Asia 2017）、SMIRK（CVPR 2023）—— BibTeX 在 `NOTICE.md` 里。
