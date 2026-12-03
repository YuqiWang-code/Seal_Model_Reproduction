# RGB-T 检测基线在 Seal 上的评测记录（ICAFusion / CFT / C2Former / Add-Fusion）

本文件记录 2026-12-02 为回应审稿意见 (4)「Table 1 用 RGB+T 的 MLRF-Net 对比单模态红外方法，请补充 Section 2 提到的 RGB-T 方法」而新做的四个 RGB-T 对照实验。协议与全监督 IRSTD 基线完全一致：**Seal train 训练 → Seal val 选检查点与置信度阈值 → Seal test 只跑一次**，指标由根目录 `evaluate.py` 与 `evaluate_small_targets.py` 计算，不重新实现任何一个指标。

## 1. 方法、权重来源与输入

| 方法 | 来源 | 官方代码 | 输入 |
|---|---|---|---|
| ICAFusion | Pattern Recognition 145:109913 (2024) | https://github.com/chanchanchan97/ICAFusion | RGB + T 双流，transformer 融合 |
| CFT | **arXiv:2111.00273**（Fang Qingyun / Han Dapeng / Wang Zhaokui, 2021；另有 SSRN 2022 预印本；未见同行评审版本——ICGNC 2024 的《Cross-Modality Fusion **Deformable** Transformer》是另三位作者的另一篇工作，其参考文献 [12] 还引用了本方法） | https://github.com/DocF/multispectral-object-detection | RGB + T 双流，CFT 融合模块 |
| C2Former | IEEE TGRS 2024 | https://github.com/yuanmaoxun/C2Former | RGB + T 双流，旋转框检测头 |
| Add-Fusion | 融合基线（UA-CMDet 等论文中的 feature-addition 对照） | CFT 代码库的 `yolov5l_fusion_add` 配置 | RGB + T 特征相加 |

- 四个模型均**从零初始化**（YOLO 系列从官方 `yolov5l.pt` 骨干初始化，C2Former 从官方 `resnet50-2stream.pth` 初始化），不使用 ImageNet 之外任何 Seal 相关预训练。
- **发表情况核查（2026-12-03）**：CFT 只有 arXiv:2111.00273（2021）与 SSRN 预印本（2022），无期刊/会议版本；因此表中 `Source` 记作 `arXiv21`，正文引用时须写「preprint」，不能写成期刊论文。同类需注意：YOLOv11-RGBT（第 41 行）为 arXiv 2025 预印本。ICAFusion（PR 2024）、C2Former（TGRS 2024）、EI2Det（TCSVT 2025）、SFFR（TGRS 2025）均为同行评审版本。
- 原计划第四个方法为 RGBT-Tiny 的 **UA-CMDet**，但其仓库依赖 torch ≤ 1.5 时代的 `mmdet` 自定义 CUDA 算子（`compile.sh` 编译 roi_align / dcn / nms 等 9 个算子），在本机 torch 2.x 下报 `src/nms_cuda.cpp:4:23: error: 'AT_CHECK' was not declared in this scope`；CUDA 10.2 无法为 RTX 4090（sm_89）生成代码，因此**改用 CFT 代码库自带的 add-fusion 配置**作为第四个对照，并在表中标注为 baseline 而非某篇论文的方法。UA-CMDet 的失败过程记录在 §6。

## 2. 数据准备

`tools/prepare_seal_rgbt_det.py` 把 Seal 的 GT 掩码转成检测框（8 连通 `ndimage.find_objects`），生成两套布局：

- `rgbt_data/yolodual/{visible,infrared,labels}/{train,val,test}` + `seal_rgbt.yaml`：YOLO 格式（`cls cx cy w h`，归一化）。
- `rgbt_data/c2former/{train,val,test}/{imgs,labels}`：`<stem>.jpg` + `<stem>_tir.jpg`，标注为 8 点旋转框 `x0 y0 x1e y0 x1e y1e x0 y1e seal 0`。

统计：train 1,500 图 / 4,300 框，val 500 / 871，test 1,983 / 7,383，全部 622×417。注意 `Seal_data/{split}/RGB` 是 `.jpg`、`T` 是 `.tif`、`GT` 是 `.png`。

## 3. 训练

服务器分工：YOLO 系列（ICAFusion / CFT / Add-Fusion）跑在 **RSML-3（172.18.232.202，2×RTX 5090）**，`rgbt_yolo` 环境（python 3.9、torch 2.8.0+cu128）；C2Former 跑在 **RSML-1（172.18.232.151，2×RTX 4090）**，`rgbt_mm` 环境（python 3.8、torch 2.0.1+cu118、mmcv-full 1.7.2、mmdet 2.28.2、mmrotate 0.3.4 fork）。

| 方法 | 命令要点 | epoch | batch | 备注 |
|---|---|---:|---:|---|
| ICAFusion | `train.py --data data/seal/seal_rgbt.yaml --cfg models/transformer/yolov5l_Transfusion_seal.yaml --weights yolov5l.pt --epochs 60 --batch-size 16 --img-size 640 640` | 60 | 16 | 640² 输入 |
| CFT | 同上，`--cfg models/transformer/yolov5l_fusion_transformer_seal.yaml` | 60 | 16 | |
| Add-Fusion | 同上，`--cfg models/transformer/yolov5l_fusion_add_seal.yaml` | 60 | 16 | `nc: 3 → 1` |
| C2Former | `tools/train.py configs/s2anet/s2anet_c2former_seal.py` | 24（schedule_2x） | 2 | batch 4 OOM，lr 0.001→0.0005 |

C2Former 的配置文件由官方 `s2anet_c2former_fpn_1x_dota_le135.py` 生成：`num_classes=1`、`fmap_size=(112,160)`（640×448 输入、stride 4），其余（C2FormerResNet、RotatedRetinaHead + ODMRefineHead、AlignConv）保持官方。**anchors 不能改**：`fmap_size` 与 anchors 数量耦合，官方 `scales=[4], ratios=[1.0]`，若扩成 9 个 anchor 会在 `mmrotate/models/detectors/utils.py:83` 报 `shape '[1,56,80,5]' is invalid for input of size 201600`。

代码层面只做了环境兼容改动，逐条列在 §6。

## 4. 检查点与阈值选择（只在 val 上做）

YOLO 系列在训练中每 epoch 在 val 上算 mAP，`best.pt` 即 val 最优（与全监督基线「val 选点」一致）。C2Former 的 fork 没有 EvalHook，于是对 epoch 18/21/24 三个检查点分别推理 val，再选 val IoU 最优者。

阈值统一规则：把检测框栅格化成掩码（`tools/det_txt_to_masks.py`）后，用 `AS1000Metrics` 在 **val** 上扫描置信度，取 **像素 IoU 最大** 的阈值，然后才在 test 上跑一次。扫描脚本 `tools/sweep_det_conf.py`，结果 JSON 在 `rgbt_baselines/eval/{icafusion,cft,addfusion}_val_sweep.json` 与 `rgbt_baselines/eval/c2f_val_e{18,21,24}_sweep.json`。

| 方法 | val 选中 | val IoU | val F1 | val Pd | val Fa |
|---|---|---:|---:|---:|---:|
| ICAFusion | conf 0.20 | 0.43407 | 0.60537 | 0.68886 | 1.174e-05 |
| CFT | conf 0.30 | 0.40900 | 0.58055 | 0.68427 | 1.309e-05 |
| Add-Fusion | conf 0.30 | 0.42291 | 0.59443 | 0.70034 | 9.538e-06 |
| C2Former | epoch 18, conf 0.20 | 0.30937 | — | — | — |

## 5. Seal test 结果（1,983 张，一次性）

| 方法 | S↑ | Fw↑ | E↑ | MAE↓ | IoU↑ | F1↑ | Pd↑ | Fa↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ICAFusion | 0.49851 | 0.53697 | 0.66184 | 0.00024913 | 0.35046 | 0.51903 | 0.71936 | 4.8983e-05 |
| CFT | 0.49827 | 0.51464 | 0.66284 | 0.00026156 | 0.34463 | 0.51261 | 0.73439 | 4.6242e-05 |
| C2Former | 0.49741 | 0.38308 | 0.62248 | 0.00044741 | 0.20033 | 0.33379 | 0.55926 | 1.9348e-04 |
| Add-Fusion | 0.49841 | 0.53327 | 0.66625 | 0.00025077 | 0.34903 | 0.51746 | 0.75538 | 4.4566e-05 |
| Ours（1105 批次，参照） | 0.49956 | 0.61966 | 0.69695 | 0.00020248 | 0.51931 | 0.68361 | 0.89151 | 1.7174e-05 |

- **IoU 口径差异（必须在正文说明）**：四个 RGB-T 方法只输出框，掩码是其轴对齐外接矩形，因此 IoU 必然受「GT 面积 / 框面积」限制；这是协议映射带来的、对它们偏严的口径，不是实现错误。表中 `Supervision` 记 `Full GT`、Modal 记 `RGB-T`，实验记录与表注须写明「box → mask 栅格化」。
- C2Former val（0.309）与 test（0.200）差距明显大于 YOLO 系列，属于 24 epoch 下旋转检测头的泛化问题，按实测记录，不据此换检查点。
- `S`/`MAE` 仍被背景主导（全背景预测 S 0.49990、MAE 0.00020553），读表时以 Fw/IoU/F1/Pd/Fa 为主，与 12 个全监督基线同一条注意事项。

## 6. 环境与代码改动清单（逐条存档）

RSML-3（`rgbt_yolo`）：
1. torch 2.0.1+cu118 在 5090（sm_120）上 `CUDA error: no kernel image is available` → 装 torch 2.8.0+cu128 / torchvision 0.23.0。
2. torch ≥2.6 默认 `weights_only=True` 无法载入 v6 时代 checkpoint → 在环境内加 `sitecustomize.py` 包一层 `kwargs.setdefault("weights_only", False)`。
3. numpy 新版本移除 `np.int`/`np.float`/`np.bool` → 替换为 `np.int64`/`np.float64`/`np.bool_`（`utils/datasets.py`、`utils/general.py`、`evaluation_script/cocoeval.py`）。
4. `ICAFusion/train.py:110` 的 val 标签路径硬编码 `'/labels/test'` → 改成 `data_dict.get('labels_test', ...)`，并在 `data/seal/seal_rgbt.yaml` 加 `labels_test: .../labels/val`。
5. `yolov5l.pt` 在 CFT 代码里无法反序列化（缺 `SPPF`）→ 在 `models/common.py` 追加 `SPPF` 实现。
6. CFT 在 torch 2.x 崩溃：`utils/loss.py:211` 的 `gj.clamp_` 对 long 张量做 float 边界 in-place clamp → 改成 `torch.clamp(gj.long(), 0, int(gain[j]) - 1)`。

RSML-1（`rgbt_mm`）：mmcv-full 1.7.2 官方索引 TLS 不可达 → 本机下载 wheel 后 `scp`；`mmdet==2.25.3` 断言 mmcv ≤1.7.0 → 升到 2.28.2；mmrotate fork 需要 `e2cnn`、`einops` 才能 import；`mmrotate.apis` 没有 `init_detector` → 用 `mmdet.models.build_detector` + `load_checkpoint` 手工构建；`mmcv.parallel.scatter` 需要整数 GPU 索引（传 `'cuda:0'` 报 `list indices must be integers`）。

UA-CMDet（未采用）：`Cython` 缺失 → 装；`The detected CUDA version (12.1) mismatches ... PyTorch (11.8)` → 用版本伪装 shim（`--version` 报 11.8、实际调用 12.1 的 nvcc）；最终卡在 `AT_CHECK` 已从 torch 移除，需 torch ≤1.5 / CUDA 10.2，与 4090（sm_89）不兼容。

## 7. 产物路径

- 服务器 RSML-3：代码 `rgbt_baselines/{ICAFusion,CFT,C2Former→c2f_preds}`，数据 `rgbt_data/`，预测 `rgbt_baselines/*/runs/detect/*/labels`、`rgbt_baselines/c2f_preds/`，评估 `rgbt_baselines/eval/<method>/{test_masks,metrics.json,metrics_four.json,metrics_small.json}`，日志 `rgbt_baselines/logs/`。
- 服务器 RSML-1：`/data/seal_rgbt/{repos,data,runs,preds,logs,tools}`；C2Former 权重 `runs/c2former_seal/epoch_18.pth`（选中）。
- 定性图：服务器 `Ours/rgbt_qualitative/v1_20261202/rgbt_qualitative.{png,pdf}`（8 行 × 6 样例：RGB / T / GT / ICAFusion / CFT / C2Former / Add-Fusion / Ours，96 px 窗口、GT 质心居中），本地预览 `docs/assets/seal_rgbt_qualitative_v1.png`。
- 本地工具：`tools/prepare_seal_rgbt_det.py`、`tools/det_txt_to_masks.py`、`tools/eval_rgbt_det.sh`、`tools/sweep_det_conf.py`、`tools/c2former_infer_txt.py`、`tools/build_rgbt_qualitative.py`。

## 8. 复现命令

```bash
# 1) 数据
python tools/prepare_seal_rgbt_det.py --out_root rgbt_data

# 2) 训练（RSML-3）
conda activate rgbt_yolo
cd rgbt_baselines/ICAFusion && python train.py --data data/seal/seal_rgbt.yaml \
  --cfg models/transformer/yolov5l_Transfusion_seal.yaml --weights yolov5l.pt \
  --epochs 60 --batch-size 16 --img-size 640 640 --device 0

# 3) val 上选阈值（栅格化 + AS1000Metrics）
python tools/sweep_det_conf.py --txt-dir <val txt> \
  --img-dir rgbt_data/yolodual/visible/val --gt-dir Seal_data/val/GT --work /tmp/sweep

# 4) test 推理 + 八项指标
python detect_twostream.py --weights runs/seal/<run>/weights/best.pt \
  --source1 .../visible/test --source2 .../infrared/test --img-size 640 \
  --conf-thres 0.05 --save-txt --save-conf --nosave --device 0 --name <run>_test
bash tools/eval_rgbt_det.sh <Method> runs/detect/<run>_test/labels rgbt_baselines/eval <conf>
```

## 9. 第二轮（2024–2026，IF > 6，仅 GPU 1）

第二轮为审稿意见补充的 4 个方法，均为 2024–2026 年、期刊影响因子 > 6 的多模态（RGB-T）检测方法，代码为作者官方实现。四个方法串行在 RSML-3 的**物理 GPU 1** 上训练（GPU 0 同时被另一个会话的 Ours 消融占用）。

### 9.1 方法与环境

| 方法 | 论文 | 代码 | 环境 |
|---|---|---|---|
| EI2Det | TCSVT 2025 | `hukefy/EI2Det` | `rgbt_yolo`（torch 2.8.0+cu128） |
| SFFR | TGRS 2025 | `qchenyu1027/SFFR` | `rgbt_yolo` |
| YOLOv11-RGBT | arXiv 2025（综合单阶段多光谱框架） | `wandahangFY/YOLOv11-RGBT` | `rgbt_yolo` |
| RGFNet | TGRS 2025 | `uavdet/RGFNet` | 未完成（见 9.5） |

平台约束：RSML-3 的两块卡是 RTX 5090（sm_120），只有 `torch 2.8.0+cu128` 提供对应内核；openmmlab 的 mmcv/mmdet 预编译包最高只到 cu121/torch 2.1（sm_90），因此**任何 mmdet / mmrotate / Paddle 系方法在 RSML-3 上无法训练**。RSML-1（4090，sm_89）可以，但本轮限定只用 GPU 1，故只选 YOLO 系代码。第一轮 C2Former 之所以跑在 RSML-1，原因相同。

### 9.2 数据

沿用第一轮的检测框数据 `rgbt_data/yolodual/`（YOLO 5 列）。YOLOv11-RGBT 的 RGBT 加载器要求成对目录（`imread(path)` + `imread(path.replace('visible','infrared'))`），因此另建硬链接树 `rgbt_data/rgbtv11/`：`visible/images/{train,val,test}`、`visible/labels/{train,val}`、`infrared/images/{train,val,test}`，配 `seal_rgbt.yaml`（`path`、`train: visible/images/train`、`val: visible/images/val`、`nc: 1`、`names: ['seal']`）。硬链接不占额外空间（409 M）。

### 9.3 代码改动（仅环境适配，不改算法）

**EI2Det**
- `data/seal/seal_rgbt.yaml`、`config/EIIDet_MFAD.yaml` 的 `nc: 6 → 1`。
- `np.int/np.float/np.bool → int/float/bool`（numpy 1.24 已移除别名）。
- `train.py:561`、`test.py:366` 的 `check_requirements()` 改为 `pass`（上游钉死 `numpy==1.18.5`，在 torch 2.8/cu128 下无法构建）。
- 新增 `models/yolo.py` 兼容层（上游把 `yolo.py` 改名为 `yolo_test.py`，加载 `yolov5l.pt` 时报 `ModuleNotFoundError: No module named 'models.yolo'`）。
- `utils/datasets.py` 的 `img2label_paths` 增加 `else: sa = 'images'` 分支（第一轮缓存按 `images/` 符号链接生成，键名既不含 `visible` 也不含 `infrared`，否则 `UnboundLocalError: local variable 'sa'`）。
- `train.py:145` 与 `test.py` 的标签目录改为读 `data_dict.get('labels_val', ...'/labels/val')`（上游写死 `'/labels/test'`，会在训练期评估测试集）。
- `utils/datasets.py:534`、`:911` 的 `assert l.shape[1] == 6` 前补一列零（作者要求 6 列，我们的标签是 5 列；后续只用 `l[:, 1:5]`）。
- 训练/推理必须 `export CUDA_VISIBLE_DEVICES=1` **在 python 启动前**生效：`train.py:227` 在 `device_count() > 1` 时启用 `DataParallel`，CUDA 已初始化后 `select_device` 再改环境变量为时已晚，会把模型摊到两块卡上并以 GPU 0 为主（曾与另一个会话的消融抢显存）。

**SFFR**
- `data/multispectral/seal_rgbt.yaml`（含 `labels_val`）、`models/yolov5l-CLLADetect.yaml` 的 `nc: 1`。
- `train.py:129` 标签目录改为 `data_dict.get('labels_val', ...)`；`check_requirements()` 置为 `pass`（注意保留缩进，否则 `IndentationError`）；`np.int → np.int64`。
- `detect_twostream.py:84` 的 `model([img.half(), img2.half()], augment=False)` 改为 `model(img.half(), img2.half(), augment=False)`——该脚本未跟上 `Model.forward(x1, x2, augment)` 的签名，否则 `TypeError: forward() missing 1 required positional argument: 'x2'`。
- 训练脚本复制为 `seal_sffr_run.py` 运行，避免被其它会话的 `pkill -f train.py` 误杀。

**YOLOv11-RGBT**
- 依赖补装 `psutil`、`efficientnet_pytorch`、`timm`、`einops`。
- **必须**用 `device='1'` 且不要预设 `CUDA_VISIBLE_DEVICES`：ultralytics 会用**逻辑**设备号覆写 `CUDA_VISIBLE_DEVICES`，若先 `CUDA_VISIBLE_DEVICES=1` 再传 `device='0'`，实际落在物理 GPU 0。
- 配置 `ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion-CAS.yaml`，`use_simotm='RGBT'`、`channels=4`、`pairs_rgb_ir=['visible','infrared']`，从零训练（`pretrained=False`），640²、batch 16、60 epoch。

### 9.4 结果

检查点与置信度阈值的选择规则与第一轮完全一致：YOLO 系取训练中 **val** 最优的 `best.pt`；阈值在 **val** 上用 `tools/sweep_det_conf.py` 扫（框→掩码后 `AS1000Metrics` 的 IoU 最大），选定后再对 test 跑一次。

| 方法 | val 最优 mAP@.5 | 选定 conf | val IoU | S | Fw | E | MAE | IoU | F1 | Pd | Fa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EI2Det | 0.5072 | 0.20 | 0.42420 | 0.49842 | 0.52552 | 0.66228 | 0.00025536 | 0.33954 | 0.50694 | 0.71096 | 4.4758e-05 |
| SFFR | 0.5809 | 0.30 | 0.42488 | 0.49861 | 0.50707 | 0.65184 | 0.00026053 | 0.34756 | 0.51584 | 0.70270 | 4.4115e-05 |
| YOLOv11-RGBT | 0.1110 | 0.05 | 0.35618 | 0.49810 | 0.37195 | 0.62536 | 0.00030686 | 0.26128 | 0.41431 | 0.53068 | 8.1100e-05 |

YOLOv11-RGBT 是三者里最弱的一行，原因写在结果里而不是靠调参掩盖：它的 `yolo11-RGBT-midfusion-CAS.yaml` 是**从零初始化**训练（仓库没有可用的 COCO RGBT 双流预训练权重，`pretrained=False`），而 ICAFusion / CFT / SFFR / EI2Det 都载入了 `yolov5l.pt` 的 COCO 权重；官方 RGBT-Tiny 训练日程是 300+ epoch，本表按与其他方法一致的 60 epoch 收敛，val mAP@0.5 只到 0.1110（前 20 epoch 一直低于 0.04）。阈值 0.05——比其它方法低——正是弱检测器的典型表现：只有当 conf 压到极低时才没有把目标全滤掉。**引用该行时须同时说明「从零训练 + 60 epoch」，否则与载入 COCO 权重的基线不可比。**

与第一轮四个 RGB-T 方法（ICAFusion IoU 0.35046、CFT 0.34463、C2Former 0.20033、Add-Fusion 0.34903）相比，本轮两个方法处于同一档（0.34–0.35），均明显低于 Ours 的 0.51931；口径完全相同（框→轴对齐外接矩形→掩码，同一套八项指标）。

**EI2Det 的坐标格式坑（重要）**：EI2Det 的 `test.py` 写出的 txt 是 `(idx, x1, y1, w, h, conf)` 的**像素左上角**格式，而它调用的 `xyxy2xywh2` 名字像"转中心点"，实际返回左上角。若按中心点解释，Seal val 上框级 AP@0.5 只有 0.0004；按左上角解释则得 0.4995，与它自己打印的 mAP@0.5 0.5072 吻合。转换脚本 `tmp/rgbt2/convert_ei2det_txt.py` 因此默认 `--format x1y1`。

### 9.5 未完成项

- **RGFNet（TGRS 2025）**：仓库基于 ultralytics 的 OBB 检测器，需 8 点旋转框标注与 `yolov8s-obb.pt` 预训练权重，且融合模块来自 `Burstormer-main`。在 GPU 1 被串行占用、且需新建 OBB 数据与调通 mamba 模块的情况下，本轮未启动。若需要补齐第 4 个方法，建议在 GPU 空闲时单独排期。
- 另有两个候选被排除：**LF-MDet（TGRS 2024）** 仓库只放了 README 与 `convert_yolo.py`（"code will be released soon"）；**M2D-LIF（ICCV 2025）** 的 `train_dist.py` 需要 `./checkpoint/monomodal/FLIR_{rgb,ir}.pt` 教师权重（百度网盘，服务器不可达），DAMSDet 为 PaddlePaddle、RSDet 为 mmdet 系（sm_120 无可用算子）。

## 10. 复杂度实测（Params / GFLOPs / FPS，行 35～41）

### 10.1 协议

与行 21～32 的 12 个全监督基线同一套 harness（`tools/measure_complexity_*`），只有输入形态随方法自身的工作分辨率变化：

- **输入**：双流方法各为 `1×3×640×640`（RGB 与热红外各一张，共两次前向的内部融合）；YOLOv11-RGBT 的 RGBT 融合模型是单张 `1×4×640×640`（RGB 3 通道 + 热红外 1 通道拼成 4 通道）；C2Former 用它的补齐工作尺寸 `1×3×448×640` ×2 流。
- **精度与批量**：FP32、batch 1、`torch.no_grad()`。
- **Params**：`sum(p.numel() for p in model.parameters())`，即全部参数（不是 thop 计数）。
- **GFLOPs**：乘加数（MACs）。YOLO 系用 `torch.utils.flop_counter.FlopCounterMode`，其报告值对 conv/matmul 是 2×MACs，故代码里再除以 2；C2Former 因 torch 2.0.1 没有 `flop_counter`，改用 `mmcv.cnn.utils.flops_counter.get_model_complexity_info`（同样除以 2）。两条路径都对齐行 21～32 的「论文 FLOPs = MACs」口径。
- **FPS**：`1 / 中位数延迟`，先跑 200 次预热把 5090 的时钟从空闲拉满，再「3 轮 ×（50 次预热 + 100 次计时）」，取最好一轮的中位数；每轮都 `torch.cuda.synchronize()`。
- **脚本**：`tools/measure_complexity_rgbt.py --kind {icafusion,cft,addfusion,sffr,ei2det,v11rgbt} --json results/complexity/<kind>.json`（服务器 `rgbt_yolo` 环境，`CUDA_VISIBLE_DEVICES=1`）；C2Former 用 `tmp/rgbt2/measure_c2former.py`（服务器 RSML-1 的 `rgbt_mm` 环境）。

### 10.2 结果（已填入 xlsx 第 13～15 列）

| 行 | 方法 | Params↓ (M) | GFLOPs↓ | FPS↑ | 输入 | 测量机 |
|---:|---|---:|---:|---:|---|---|
| 35 | ICAFusion | 120.252 | 96.111 | 73.79 | 2×3×640² | RTX 5090 |
| 36 | CFT | 207.850 | 112.407 | 41.63 | 2×3×640² | RTX 5090 |
| 37 | C2Former | 120.811 | 62.162 | 38.53 | 2×3×448×640 | **RTX 4090** |
| 38 | Add-Fusion | 73.707 | 94.790 | 91.68 | 2×3×640² | RTX 5090 |
| 39 | EI2Det | 128.587 | 110.189 | 56.54 | 2×3×640² | RTX 5090 |
| 40 | SFFR | 167.177 | 110.842 | 51.93 | 2×3×640² | RTX 5090 |
| 41 | YOLOv11-RGBT | 3.895 | 4.925 | 115.56 | 1×4×640² | RTX 5090 |

### 10.3 读表注意

1. **与行 21～32 不是同一输入尺寸**：那 12 个基线是单窗 `1×C×256×256`，这里是 `640²` 的双（或 4 通道）输入，GFLOPs 不能直接横向比较；要比较请换算成「一张 Seal 图」的成本（下一条）。
2. **一张 Seal 图（622×417）在这些检测器里只做 1 次 letterbox 到 640² 的前向**，不像行 21～32 那样需要 12 个 256² 滑窗，所以单图成本 ≈ 表中 GFLOPs，单图吞吐 ≈ 表中 FPS（行 21～32 是单图成本 ≈ 12×GFLOPs、吞吐 ≈ FPS/12）。正文若要给「每图成本」，请按这条换算后再和 Ours 的 5935.7 G/图、9.65 图/秒并列。
3. **C2Former 的 FPS 不可与其余六行直接比较**：mmcv 1.7.2 没有 sm_120 的预编译包，它只能在 RSML-1 的 RTX 4090 上跑（同批测试里 5090 相对 3090 快 2.1–4.6×，4090 与 5090 的比值未标定）。其 Params/GFLOPs 与硬件无关，可以横向用。
4. **YOLOv11-RGBT 的 3.895 M 是 `yolo11-RGBT-midfusion-CAS.yaml` 的默认（n 级）宽度**，不是 YOLO11-l。该行本来就标注了「从零训练 + 60 epoch」（无可用双流 COCO 权重），复杂度一栏同样必须带这个说明，否则 3.895 M / 4.925 G 会被误读成「方法本身很轻」。若要给它一个 l 级规模，需要按 `scales` 显式指定并重训 300+ epoch。
5. 交叉核对：CFT 的训练日志自报 `207,850,038 params`，与表中 207.850 M 完全一致；ICAFusion/SFFR/EI2Det 的双流主干都在 640² 下 95–112 GFLOPs，量级一致，说明计数口径没有跑偏。
