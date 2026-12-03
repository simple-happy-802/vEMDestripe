import hashlib

import torch

from vemdestripe.model import DEFAULT_CHECKPOINT, VEMDestripe


def test_included_checkpoint_matches_public_model():
    path = DEFAULT_CHECKPOINT
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "9dc1c35debd78256c35419fb36dd2111c4176a0b9da30f3bdabf537f43d82321"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["method_name"] == "vEMDestripe"
    assert checkpoint["architecture"] == "E1"
    assert checkpoint["epoch"] == 197
    assert checkpoint["reference_block_size"] == 32
    assert checkpoint["num_reference"] == 16
    result = VEMDestripe().load_state_dict(checkpoint["model_state_dict"], strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys

