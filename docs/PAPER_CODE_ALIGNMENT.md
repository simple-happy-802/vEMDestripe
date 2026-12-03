# Paper and release configuration

All main experiments used the optimized [E1 block32 checkpoint](../checkpoints/vemdestripe_e1_block32/best.pth). The independently trained block16 checkpoint was used only for the block-size ablation.

| Setting | Released optimized inference |
| --- | --- |
| Model weights | E1, epoch 197 |
| Reference block size | 32 × 32 pixels in XY |
| Selected reference sections | 16 from the input stack |
| Axial calibration scale | Gaussian σ = 16 sections |
| Export SHA-256 | `9dc1c35debd78256c35419fb36dd2111c4176a0b9da30f3bdabf537f43d82321` |

Use `infer_optimized.py` for the [optimized PNG workflow](OPTIMIZED_INFERENCE.md). The TIFF/directory interface (`infer.py`) uses the same weights by default and supports a separate, screened reference pool. It has its own [postprocessing options](METHOD.md#original-inference-postprocessing). To reproduce an individual experiment, match the recorded reference sections, preprocessing and calibration as well as the checkpoint.
