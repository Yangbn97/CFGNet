# Third party sources

This file records upstream sources referenced by the research implementation. It does not grant a new license for third-party code.

## InfMAE

`models/infmae.py` retains the InfMAE architecture used by CFGNet. The original `models_infmae_skip4.py` was renamed; `models/infmae_backbone.py` adapts its features for segmentation.

Source: [liufangcen/InfMAE](https://github.com/liufangcen/InfMAE).

The upstream README states: “This code is only freely available for non-commercial research use.” It identifies Chongqing University of Posts and Telecommunications as the copyright holder and provides contact information for other uses. Consult the upstream terms for the encoder and pretrained weights.

## Transformer and convolution blocks

`models/vision_transformer.py` retains the blocks needed by the InfMAE encoder and its registered decoder. The original source comments reference:

- [PyTorch Image Models (timm)](https://github.com/rwightman/pytorch-image-models), in particular its vision transformer implementation.
- [ConvMAE](https://github.com/Alpha-VL/ConvMAE).

The InfMAE repository also acknowledges [MAE](https://github.com/facebookresearch/mae) and its MCMAE predecessor. No ownership of these upstream contributions is claimed.

## Positional embeddings

`util/pos_embed.py` retains the original sine/cosine embedding and interpolation routines. Its source comments reference:

- [TensorFlow Transformer utilities](https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py).
- [MoCo v3](https://github.com/facebookresearch/moco-v3).

## CFGNet license status

No project-level license is assigned in this preparation copy. Third-party conditions continue to apply; this file does not replace upstream licenses or authorize redistribution of datasets or checkpoints.
