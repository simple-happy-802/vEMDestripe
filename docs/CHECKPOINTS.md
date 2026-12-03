# Checkpoint compatibility

The public `VEMDestripe` module preserves the submodule names and tensor shapes used by the supplied development checkpoint. A strict compatibility check gave:

```text
trainable parameters: 1,909,811
state-dict entries:    205
missing keys:          0
unexpected keys:       0
shape mismatches:      0
```

Both raw state dictionaries and trainer checkpoints containing `model_state_dict` are accepted by `infer.py`. Checkpoints saved under `DistributedDataParallel` with a leading `module.` prefix are normalized before strict loading.

The [released E1 checkpoint](../checkpoints/vemdestripe_e1_block32/best.pth) records architecture `E1`, epoch 197, 16 reference sections and a reference block size of 32 pixels. Its file SHA-256 is `9dc1c35debd78256c35419fb36dd2111c4176a0b9da30f3bdabf537f43d82321`. To verify the export from the repository root, run `(cd checkpoints && sha256sum -c CHECKSUMS.sha256)`.
