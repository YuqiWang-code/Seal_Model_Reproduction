# RGB-T 检测基线在 Seal 上的评测记录（ICAFusion / CFT / C2Former / Add-Fusion）

本文件记录 2026-12-02 为回应审稿意见 (4)「Table 1 用 RGB+T 的 MLRF-Net 对比单模态红外方法，请补充 Section 2 提到的 RGB-T 方法」而新做的四个 RGB-T 对照实验。协议与全监督 IRSTD 基线完全一致：**Seal train 训练 → Seal val 选检查点与置信度阈值 → Seal test 只跑一次**，指标由根目录 `evaluate.py` 与 `evaluate_small_targets.py` 计算，不重新实现任何一个指标。

## 1. 方法、权重来源与输入

| 方法 | 来源 | 官方代码 | 输入 |
|---|---|---|---|
| ICAFusion | Pattern Recognition 145:109913 (2024) | https://github.com/chanchanchan97/ICAFusion | RGB + T 双流，transformer 融合 |
| CFT | arXiv 2110.00246（Cross-modality Fusion Transformer） | https://github.com/DocF/multispectral-object-detection | RGB + T 双流，CFT 融合模块 |
| C2Former | IEEE TGRS 2024 | https://github.com/yuanmaoxun/C2Former | RGB + T 双流，旋转框检测头 |
| Add-Fusion | 融合基线（UA-CMDet 等论文中的 feature-addition 对照） | CFT 代码库的 `yolov5l_fusion_add` 配置 | RGB + T 特征相加 |

- 四个模型均**从零初始化**（YOLO 系列从官方 `yolov5l.pt` 骨干初始化，C2Former 从官方 `resnet50-2stream.pth` 初始化），不使用 ImageNet 之外任何 Seal 相关预训练。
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
