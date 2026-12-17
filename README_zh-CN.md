# vEMDestripe 中文使用说明

[English documentation](README.md)

本目录是论文方法 **vEMDestripe** 的独立开源整理版，包含训练数据生成、固定网络结构、固定损失函数、训练、推理、批量评估和 Slurm 脚本。公开代码中不再使用开发阶段实验编号作为算法名称。

## Google Colab 完整流程对比演示

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simple-happy-802/vEMDestripe/blob/main/colab/vEMDestripe_Bumbarger_Pipeline_Demo.ipynb)

Bumbarger13 演示从连续 64 张原图中自动选出 16 张参考片，现场运行 E1 与 σ16 校准。可以查看参考片、原图和校准结果同位置的 XZ、YZ 对照，以及中央 32 张的五组结果。[演示说明](colab/发布与使用.md)

## 自动选择参考切片与整卷推理

[安装依赖](README.md#installation)后，把一个完整体数据的 8 位灰度 PNG 按原生 Z 顺序编号，放入 `input/volume_a/`。在 NVIDIA 显卡上使用快速推理时，请安装支持 CUDA 的 PyTorch，并指定一个尚不存在的输出目录。

```bash
python infer_optimized.py --input-dir input/volume_a --output-dir results/volume_a --device cuda --batch-size auto
```

默认选片程序会检查大片暗区、亮区和亮度不均，从不同深度选出 16 张亮度、对比度相近的参考片。E1 分批处理切片，所有批次共用同一张参考图。推理完成后，程序沿 Z 轴进行 σ16 校准，以原始输入的整卷均值和标准差为目标调整亮度和对比度。

* **批量大小。** 默认的 `auto` 根据当前可用显存和切片尺寸选择每批片数，最多 32 张。可用 `--batch-size 4` 指定每批 4 张，或用 `--batch-size 1` 逐张处理。显存不足时程序会减小批量并重试。省略 `--device` 时使用 CPU，自动模式每次处理 1 张。
* **输出结果。** 校准后的 PNG 保存在 `results/volume_a/restored/`。`results/volume_a/processing.json` 中的 `reference_files` 和 `batching` 分别记录参考片文件名和实际批量设置。

如需提前检查选片结果，可先在 CPU 上对原始输入运行以下命令。

```bash
python infer_optimized.py --select-only --input-dir input/volume_a --output-dir review/volume_a
```

打开 `review/volume_a/reference_sections.png`，可在统一灰阶下查看参考片。`reference_selection.json` 记录原始文件名和从 0 开始的 Z 索引。整卷推理时沿用相同的原始输入和选片模式。如需复现旧版自动选片，在两条命令中都加上 `--reference-selection legacy`。输入要求、Python 用法和显存管理详见[优化推理说明](docs/OPTIMIZED_INFERENCE.md#中文)。[本地网页演示](demo/README.md)也会自动选片。

### 可选的半幅亮暗分区校正（默认关闭）

适用于已配准的体数据：个别 XY 切片出现清晰的半幅亮暗分界，两侧均可辨认组织纹理，而相邻切片的同一位置没有这条分界。如果只是整张切片相对前后层偏亮或偏暗，使用上面的默认 E1 + σ16 流程即可。

```bash
python infer_optimized.py --input-dir input/volume_a --output-dir results/volume_a_regional --device cuda --regional-correction
```

程序从原始切片检测分界，在 σ16 之后执行分区校正。输入 PNG 文件名末尾应为连续的原生 Z 编号。最终图像写入 `restored/`，`regional_decisions.csv` 按文件名记录每层是否校正及跳过原因。详见[适用范围与输出说明](docs/OPTIMIZED_INFERENCE.md#半幅亮暗分区校正)。

论文所有主实验均使用[优化版 E1 block32 权重](checkpoints/vemdestripe_e1_block32/best.pth)。独立训练的 block16 仅用于消融对照。优化版流程选择 16 张参考切片，对其均值图做 32×32 像素分块平均。下方单独提交的 Slurm 推理任务默认加载同一份 E1 权重，见[复现说明](docs/PAPER_CODE_ALIGNMENT.md)。

## 服务器快速运行

将整个 `vEMDestripe` 文件夹上传到服务器，例如：

```text
/path/to/vEMDestripe
```

进入项目并创建日志目录：

```bash
cd /path/to/vEMDestripe
mkdir -p logs data/clean_tifs test_data references
```

将用于合成训练数据的无条纹 TIFF 体数据放入 `data/clean_tifs/`。如果手动运行，请确认前一个任务成功结束后再提交下一个任务：

```bash
sbatch scripts/01_generate_data.sbatch
sbatch scripts/02_train.sbatch
sbatch scripts/03_infer.sbatch
sbatch scripts/04_evaluate.sbatch
```

不要把上面四条命令一次性连续提交，因为它们本身没有 Slurm 依赖关系。更推荐使用自动依赖脚本：

```bash
bash scripts/submit_pipeline.sh
```

已有训练数据时跳过生成：

```bash
SKIP_DATA=true DATA_DIR=/你的训练数据路径 bash scripts/submit_pipeline.sh
```

一键流程会把本次重训得到的 `checkpoints/vemdestripe_block32_retrain_seed42/best.pth` 自动传给推理任务。若只想评估项目内已经附带的论文权重，请直接提交 `scripts/03_infer.sbatch`，不要运行重训流水线。

只使用已有权重推理：

```bash
sbatch --export=ALL,MODEL_PATH=/path/to/best.pth,TEST_DATA_ROOT=/path/to/test_data scripts/03_infer.sbatch
```

如果测试集是 `test_medium`：

```bash
sbatch --export=ALL,MODEL_PATH=/path/to/best.pth,TEST_DATA_ROOT=/path/to/test_medium scripts/03_infer.sbatch
```

使用上述 Slurm 推理脚本处理真实数据时，在 `references/<数据集名>/` 中放置独立人工筛选的参考切片。对于带配对标签的模拟测试集，脚本允许使用 `groundtruth/` 作为复现实验用参考池，但论文中必须明确说明，且不能把这种结果当作无标签真实场景性能。

训练与推理细节分别见 [docs/DATA.md](docs/DATA.md)、[docs/METHOD.md](docs/METHOD.md) 和 [docs/EVALUATION.md](docs/EVALUATION.md)。

## 最终输出和评估

原版 `infer.py` 目录模式在推理后执行输出处理。最终 PNG 写入指定输出目录，
中间文件保存在 `network_raw/`。评估时读取最终文件。命令选项见
[原版推理说明](docs/METHOD.md#original-inference-postprocessing)。
