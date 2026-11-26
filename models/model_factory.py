from typing import List, Optional
import torch.nn as nn


def resolve_aux_weights(*dataset_paths: str) -> List[float]:
    """Select fixed RSS weights [s4, s8, s16] from the dataset paths."""
    # Recognize the dataset name in either its root or its split-list paths.
    if any('irstd-1k' in str(path).lower() for path in dataset_paths):
        return [0.5, 0.5, 0.5]
    return [0.6, 0.3, 0.5]


def create_model(
    pretrain_path: Optional[str] = None,
    aux_weights: List[float] = [0.6, 0.3, 0.5],
) -> nn.Module:
    """Construct the released InfMAE-based CFGNet. Auxiliary weights are ordered [s4, s8, s16]."""
    from models.cfgnet import CFGNet
    return CFGNet(pretrain_path=pretrain_path, aux_weights=aux_weights)
