import torch

from dflab.detectors_ssl import _fairseq_to_hf


def test_fairseq_to_hf_nombres():
    z = torch.zeros(1)
    claves = ["feature_extractor.conv_layers.3.0.weight", "feature_extractor.conv_layers.3.2.1.bias",
              "post_extract_proj.weight", "layer_norm.bias", "mask_emb", "encoder.pos_conv.0.weight_g",
              "encoder.layer_norm.weight", "encoder.layers.5.self_attn.q_proj.bias",
              "encoder.layers.5.self_attn_layer_norm.weight", "encoder.layers.5.fc1.weight",
              "encoder.layers.5.fc2.bias", "encoder.layers.5.final_layer_norm.bias",
              "final_proj.weight", "quantizer.vars", "project_q.bias"]
    out = _fairseq_to_hf({"m_ssl.model." + k: z for k in claves} | {"proj_fc.weight": z})
    assert set(out) == {
        "feature_extractor.conv_layers.3.conv.weight", "feature_extractor.conv_layers.3.layer_norm.bias",
        "feature_projection.projection.weight", "feature_projection.layer_norm.bias",
        "masked_spec_embed", "encoder.pos_conv_embed.conv.weight_g", "encoder.layer_norm.weight",
        "encoder.layers.5.attention.q_proj.bias", "encoder.layers.5.layer_norm.weight",
        "encoder.layers.5.feed_forward.intermediate_dense.weight",
        "encoder.layers.5.feed_forward.output_dense.bias", "encoder.layers.5.final_layer_norm.bias"}
