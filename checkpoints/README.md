# Released checkpoint

All main experiments used the optimized [E1 block32 weights](vemdestripe_e1_block32/best.pth). The independently trained block16 model was an ablation control. Both inference entry points default to E1 block32.

The portable export preserves all 205 state tensors of the E1 epoch-197 checkpoint and loads with PyTorch's weights-only mode. Its SHA-256 is `9dc1c35debd78256c35419fb36dd2111c4176a0b9da30f3bdabf537f43d82321`. From this directory, run `sha256sum -c CHECKSUMS.sha256` to verify the download.

The source training checkpoint's SHA-256 is `43a700e52ef72b21590bbd6ad069aa699f829d90abf27aa256aa2dd599e8a505`.
