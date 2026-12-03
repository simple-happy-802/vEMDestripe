# Optimized inference / 优化推理

`infer_optimized.py` runs the fixed E1 workflow. The default selector (`quality`) examines each native XY section for large dark or bright regions and uneven illumination. It selects reference sections with similar brightness and contrast across the stack. The selected sections are averaged in float32 and pooled in 32 × 32-pixel blocks to form the network reference. Inference and photometric calibration use the native grid.

### Input and output directories

Install the [project dependencies](../README.md#installation). Place the complete volume of single-channel 8-bit PNG sections directly in one folder. Use a consistent numeric filename pattern, such as `slice_00001.png`, in Z order. All sections must have the same dimensions, at least 32 pixels and divisible by eight on each side. The selector requires at least 16 usable sections. For both preview and restoration, give a **new directory outside the input folder** as the output. The command creates this directory.

### How the 16 references are chosen

In `spatial-v1`, each candidate in the final group must have a mean within 8 grey levels of the same anchor section and an intensity standard deviation between 1/1.20 and 1.20 times the anchor's. The selector ranks candidates by their proximity to the typical mean, standard deviation and 90th–10th percentile intensity span of the usable sections, together with spatial quality. The command and local demo request 16 sections. The Python selector's `count` parameter sets both the requested number and the number of depth bins. The selector takes one candidate from each occupied bin, skips bins with no qualifying candidate, and fills the remaining places from qualified sections elsewhere in the stack, favouring depth separation. If spatial screening or the brightness and contrast limits leave too few candidates, processing stops with the reason.

Spatial checks measure concentrations of near-black (≤16) or near-white (≥239) pixels on the 8-bit scale, large nearly featureless regions and broad intensity changes across rows or columns. Naturally dark or bright tissue can also trigger these checks. The report includes the number passing spatial checks, counts by rejection reason, depth coverage and measurements for each selected section.

### Preview the selection

```bash
python infer_optimized.py --select-only --input-dir input/volume_a --output-dir review/volume_a
```

This uses the same section ordering and selector as inference and requires only the CPU and the installed software. Open `reference_sections.png` to compare the selected sections at a common 0–255 grey window. The labels are zero-based native Z indices in the naturally sorted input stack. In `reference_selection.json`, `reference_files` lists the corresponding filenames and `reference_selection` contains the indices, version and selection details.

For the `quality` selector, check `depth_bins_covered` against `depth_bins_total` to see how much of the stack the selection represents. In `selected`, each record contains the mean, standard deviation (`sd`) and intensity span (`p90_minus_p10`) of one reference. Rejection counts can overlap when a section meets several exclusion criteria. If selection stops, the message distinguishes too few sections, too few spatially usable sections, and too few with compatible brightness and contrast. Check that the input is the complete native stack, and use the original PNGs to inspect tissue that is naturally very dark or bright.

### Restore the volume

After reviewing the preview, pass the same **original PNG directory** to inference. The selector runs again. The same files and selection mode give the same reference sections. The JSON is a record for review and reproducibility.

```bash
python infer_optimized.py --input-dir input/volume_a --output-dir results/volume_a --device cuda
```

Use `--device cpu` for a CPU run. The default checkpoint is the bundled portable E1 export. `--checkpoint` accepts another copy of the same verified file. See the [checkpoint record](../checkpoints/README.md) for its origin and [SHA-256](../checkpoints/CHECKSUMS.sha256) for the released checksum.

After E1 inference, the optimized pipeline automatically smooths the section means and log standard deviations along Z (Gaussian σ = 16 native sections) and applies a per-section intensity mapping. The complete original volume supplies the target mean and standard deviation. The final images in `restored/` already include this calibration. Both selector modes use this step during restoration; `--select-only` stops after selection. See the [σ16 calibration implementation](../vemdestripe/optimized_alignment.py).

To reproduce a run that used the earlier automatic selector, add `--reference-selection legacy`. It ranks sections by whole-image brightness, contrast and saturation, and picks one per group of eligible sections. The local web demo uses the default quality selector.

Choose a fresh output directory. `restored/` contains the final lossless PNGs with the input filenames. In `processing.json`, `reference_files` lists the selected filenames and `reference_selection` records the selector mode, version and selection details. The record also includes input order and hashes, checkpoint hash, geometry, device and processing time. The timer includes checkpoint loading, reference selection, inference, postprocessing and saving the PNGs. Use the final images for evaluation.

The [TIFF/directory workflow](METHOD.md#original-inference-postprocessing) defaults to the same E1 block32 weights and has its own postprocessing options. The [Bumbarger13 notebook](../colab/README.md) documents the source of its saved comparison assets.

## 中文

优化版使用固定 E1 权重。默认选片模式 `quality` 逐张检查原生 XY 切片中的大面积暗区、亮区和局部亮度不均，在不同深度选择亮度和对比度接近的参考片。程序对选中的切片取浮点均值，再进行 32 × 32 像素分块平均，得到输入网络的共享参考图。

**输入要求。** 将一个完整体数据的 8 位单通道灰度 PNG 直接放在同一目录，按原生 Z 顺序编号，例如 `slice_00001.png`。各层 XY 尺寸相同，每边至少 32 像素且是 8 的倍数。输入至少要有 16 张可用参考片。预览和整卷推理各指定一个尚不存在的输出目录，两者均须位于输入目录之外。

`spatial-v1` 用一张合格切片作为共同基准。候选组内每一张的平均灰度与基准相差最多 8 级，灰度标准差在基准值的 1/1.20 至 1.20 倍之间。排序时综合考虑空间质量，以及该片的灰度均值、标准差、第 90 与第 10 百分位灰度之差是否接近合格切片的典型值。命令行与本地网页演示均选 16 张。Python 选片函数的 `count` 同时决定所需片数和深度分区数。每个有合格候选片的分区先取一张，缺少合格片的分区直接跳过，剩余名额从其他区域的合格候选片中补足，兼顾深度间距。若空间筛查或亮度、对比度要求使候选片总数不足，程序会停止并说明原因。

空间筛查检查 8 位灰度下局部集中的近黑（≤16）或近白（≥239）像素、大片接近无纹理的区域以及跨行或跨列的大幅亮度变化。天然偏暗或偏亮的组织也可能触发这些条件，可结合统一灰窗的预览核对。记录列出通过空间筛查的片数、各项剔除数量、深度覆盖和每张入选片的测量值。

需要重现旧版自动选片结果时，加上 `--reference-selection legacy`。旧规则使用整张图的亮度、对比度和饱和像素比例，从分组后的候选切片中各取一张。本地网页演示默认使用 `quality`。另一个入口 `infer.py` 使用原版模型及其单独的参考片设置。

**先审阅选片。** 在已安装项目依赖的机器上运行以下命令。此步可在 CPU 上完成，无需加载权重。

```bash
python infer_optimized.py --select-only --input-dir input/volume_a --output-dir review/volume_a
```

打开 `reference_sections.png`，在统一的 0–255 灰阶下比较参考片。图中 Z 编号是输入文件按自然顺序排序后、从 0 开始的切片索引。`reference_selection.json` 给出与索引对应的原始文件名。在默认 `quality` 模式下，可用 `depth_bins_covered` 和 `depth_bins_total` 核对深度覆盖，查看 `selected` 中每张片的均值、标准差和百分位灰度跨度。一张切片可能同时触发多项剔除条件。若提示候选不足，先核对是否输入了完整原生体数据，并结合原始 PNG 检查是否存在组织本身偏暗或偏亮的区域。

**再运行整卷推理。** 审阅后，将同一份原始 PNG 目录传给推理命令。输入文件、选片模式一致时，程序重新选出的参考片与预览一致。

```bash
python infer_optimized.py --input-dir input/volume_a --output-dir results/volume_a --device cuda
```

CPU 推理使用 `--device cpu`。E1 推理完成后，程序沿 Z 对各层的平均灰度和灰度标准差的对数作高斯平滑（σ = 16 张原生切片），再以完整原始输入的整卷均值和标准差为目标，逐层校准强度。两种选片模式在整卷推理时都会自动执行这一步；`--select-only` 只导出选片。[σ16 校准实现](../vemdestripe/optimized_alignment.py)

最终无损 PNG 保存在 `restored/`，已完成校准，文件名与输入一致。处理记录 `processing.json` 中，`reference_files` 列出选中的文件名，`reference_selection` 记录选片模式、版本和选择详情。记录还包括输入顺序、尺寸、校验值和用时。ZIP 上传和截面查看见[网页演示](../demo/README.md)。
