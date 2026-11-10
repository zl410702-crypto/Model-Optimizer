"""Export-only fixed-query SpatialCrossAttention for varying camera visibility."""

from contextlib import contextmanager
import types

import torch
import torch.nn.functional as F

from .inference_only.spatial_cross_attention import SpatialCrossAttention


def fixed_chunk_linear(x, linear, chunk_size=640):
    outputs = []
    for start in range(0, x.shape[1], chunk_size):
        chunk = x[:, start:start + chunk_size]
        valid = chunk.shape[1]
        if valid < chunk_size:
            chunk = F.pad(chunk, (0, 0, 0, chunk_size - valid))
        outputs.append(linear(chunk)[:, :valid])
    return torch.cat(outputs, dim=1)


@contextmanager
def chunk_deformable_linear(attention):
    originals = []
    try:
        for name in ('sampling_offsets', 'attention_weights'):
            linear = getattr(attention, name)
            originals.append((linear, linear.forward))
            original = linear.forward

            def wrapped(this, x, _original=original):
                return fixed_chunk_linear(x, _original)

            linear.forward = types.MethodType(wrapped, linear)
        yield
    finally:
        for linear, original in originals:
            linear.forward = original


def static_sca_forward(attention, query, key, value, residual=None,
                       query_pos=None, reference_points_cam=None, bev_mask=None,
                       spatial_shapes=None, level_start_index=None, **kwargs):
    del kwargs
    inp_residual = query if residual is None else residual
    if query_pos is not None:
        query = query + query_pos
    batch, queries, channels = query.shape
    references = reference_points_cam.permute(1, 0, 2, 3, 4)
    valid = (bev_mask.sum(-1) > 0).permute(1, 0, 2)
    references = torch.where(valid[..., None, None], references,
                             references.new_tensor(0.5))
    camera_queries = query.unsqueeze(1).expand(batch, attention.num_cams,
                                                queries, channels)
    cameras, samples, key_batch, _ = key.shape
    if cameras != attention.num_cams or key_batch != batch:
        raise ValueError('Camera feature layout mismatch')
    key = key.permute(2, 0, 1, 3).reshape(batch * cameras, samples, channels)
    value = value.permute(2, 0, 1, 3).reshape(batch * cameras, samples, channels)
    anchors = references.shape[3]
    with chunk_deformable_linear(attention.deformable_attention):
        camera_features = attention.deformable_attention(
            camera_queries.reshape(batch * cameras, queries, channels),
            key=key, value=value,
            reference_points=references.reshape(batch * cameras, queries, anchors, 2),
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index).reshape(
                batch, cameras, queries, channels)
    camera_features = camera_features * valid.unsqueeze(-1).to(camera_features.dtype)
    slots = torch.zeros_like(query)
    for index in range(cameras):
        slots = slots + camera_features[:, index]
    count = valid.to(camera_features.dtype).sum(1).clamp(min=1)
    return attention.dropout(attention.output_proj(slots / count[..., None])) + inp_residual


@contextmanager
def static_sca(model):
    originals = []
    try:
        for module in model.modules():
            if isinstance(module, SpatialCrossAttention):
                originals.append((module, module.forward))

                def wrapped(this, *args, **kwargs):
                    return static_sca_forward(this, *args, **kwargs)

                module.forward = types.MethodType(wrapped, module)
        yield
    finally:
        for module, original in originals:
            module.forward = original
