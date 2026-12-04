"""Model 3: image-conditioned global and per-filter residual gates.

Inspired by GDIP (https://arxiv.org/abs/2209.14922), not a reproduction:
we retain Model 2's sequential filters and use explicit identity bypasses.
GDIP instead mixes normalized, parallel filter outputs, including identity.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.adaptive_yolo import AdaptiveEnhancement, AdaptiveDetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer


FILTER_NAMES = ('white_balance', 'gamma', 'tone', 'contrast', 'sharpen')
FILTER_NORMALIZATIONS = ('none', 'minmax')
MINMAX_EPS = 1e-6


class GatedEnhancement(AdaptiveEnhancement):
    """Soft selection of any combination of filters, plus a whole-image bypass.

    controls() exposes a Bx1 global gate and Bx5 filter gates, all conditioned
    on the original input. Sigmoids approach zero/one but are not binary routing;
    enabled filters are still computed. Explicit zero gates give exact identity.
    """

    def __init__(self, enabled_filters=FILTER_NAMES, gate_init=0.5, filter_normalization='none'):
        super().__init__()
        if filter_normalization not in FILTER_NORMALIZATIONS:
            raise ValueError(f'filter_normalization must be one of {FILTER_NORMALIZATIONS}.')
        self.filter_normalization = filter_normalization
        if not 0 < gate_init < 1:
            raise ValueError('gate_init must be strictly between zero and one.')
        enabled_filters = tuple(enabled_filters)
        unknown = set(enabled_filters) - set(FILTER_NAMES)
        if unknown or len(set(enabled_filters)) != len(enabled_filters):
            raise ValueError(f'Expected unique filter names from {FILTER_NAMES}, got {enabled_filters}.')
        # Canonical order is fixed, independent of the order in the CLI argument.
        self.enabled_filters = tuple(name for name in FILTER_NAMES if name in enabled_filters)
        self.gate_init = float(gate_init)
        self.register_buffer('filter_mask', torch.tensor(
            [name in self.enabled_filters for name in FILTER_NAMES], dtype=torch.bool))
        self.gate_head = nn.Linear(64, 1 + len(FILTER_NAMES))
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, math.log(gate_init / (1 - gate_init)))
        # Filter parameters start at identity. With min-max enabled, even a neutral
        # filter can stretch the image; only the explicit gates guarantee bypass.

    def controller_logits(self, image):
        small = F.interpolate(image, size=(256, 256), mode='bilinear', align_corners=False)
        small = small.to(self.features[0].weight.dtype)
        hidden = F.leaky_relu(self.hidden(self.features(small).flatten(1)), 0.1)
        return self.head(hidden).float(), self.gate_head(hidden).float()

    def controls(self, image):
        raw, gate_logits = self.controller_logits(image)
        gates = torch.sigmoid(gate_logits)
        gains = torch.exp(0.2 * torch.tanh(raw[:, :3]))
        gains = gains / (gains * self.luma.float().flatten()).sum(1, keepdim=True)
        return {
            'white_balance': gains,
            'gamma': torch.exp(math.log(1.5) * torch.tanh(raw[:, 3:4])),
            'tone_slopes': torch.exp(math.log(2) * torch.tanh(raw[:, 4:12])),
            'contrast': 0.5 * torch.tanh(raw[:, 12:13]),
            'sharpen': 0.5 * torch.tanh(raw[:, 13:14]),
            'global_gate': gates[:, :1],
            'filter_gates': gates[:, 1:] * self.filter_mask,
        }

    def normalize_filter(self, image):
        """Normalize one filtered image per sample, using a shared RGB range.

        Called in float32 before the local gate. Nearly constant images retain
        their filtered values instead of dividing by a vanishing range. The
        fallback mode also preserves behavior of older pickled Model 3 objects.
        """
        if getattr(self, 'filter_normalization', 'none') == 'none':
            return image
        minimum = image.amin(dim=(1, 2, 3), keepdim=True)
        span = image.amax(dim=(1, 2, 3), keepdim=True) - minimum
        normalized = (image - minimum) / span.clamp_min(MINMAX_EPS)
        return torch.where(span > MINMAX_EPS, normalized, image)

    def apply_controls(self, image, controls):
        dtype = image.dtype
        with torch.autocast(device_type=image.device.type, enabled=False):
            original = image.float()
            x = original
            gates = controls['filter_gates'].float().clamp(0, 1) * self.filter_mask

            def blend(before, after, index):
                after = self.normalize_filter(after)
                return before + gates[:, index, None, None, None] * (after - before)

            if 'white_balance' in self.enabled_filters:
                filtered = (x * controls['white_balance'].float()[:, :, None, None]).clamp(0, 1)
                x = blend(x, filtered, 0)
            if 'gamma' in self.enabled_filters:
                gamma = controls['gamma'].float()[:, :, None, None]
                filtered = torch.where(x > 0, x.clamp_min(1e-7).pow(gamma), x)
                x = blend(x, filtered, 1)
            if 'tone' in self.enabled_filters:
                slopes = controls['tone_slopes'].float()
                slopes = slopes / slopes.mean(1, keepdim=True)
                filtered = x
                for i in range(8):
                    filtered = filtered + (x - i / 8).clamp(0, 1 / 8) * (slopes[:, i, None, None, None] - 1)
                x = blend(x, filtered.clamp(0, 1), 2)
            if 'contrast' in self.enabled_filters:
                lum = (x * self.luma.float()).sum(1, keepdim=True)
                curved = 0.5 - 0.5 * torch.cos(math.pi * lum)
                contrast_image = x * (curved / lum.clamp_min(1e-7))
                filtered = (x + controls['contrast'].float()[:, :, None, None] * (contrast_image - x)).clamp(0, 1)
                x = blend(x, filtered, 3)
            if 'sharpen' in self.enabled_filters:
                k = self.blur_kernel.float()
                blurred = F.conv2d(F.pad(x, (12, 12, 0, 0), mode='reflect'),
                                   k.view(1, 1, 1, 25).expand(3, 1, 1, 25), groups=3)
                blurred = F.conv2d(F.pad(blurred, (0, 0, 12, 12), mode='reflect'),
                                   k.view(1, 1, 25, 1).expand(3, 1, 25, 1), groups=3)
                filtered = (x + controls['sharpen'].float()[:, :, None, None] * (x - blurred)).clamp(0, 1)
                x = blend(x, filtered, 4)
            alpha = controls['global_gate'].float().clamp(0, 1)[:, :, None, None]
            return (original + alpha * (x - original)).clamp(0, 1).to(dtype)


class GatedDetectionModel(AdaptiveDetectionModel):
    def __init__(self, cfg='yolo11n.yaml', ch=3, nc=None, verbose=True,
                 enabled_filters=FILTER_NAMES, gate_init=0.5, filter_normalization='none'):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.enhancement = GatedEnhancement(enabled_filters=enabled_filters, gate_init=gate_init,
                                           filter_normalization=filter_normalization)


class GatedDetectionTrainer(DetectionTrainer):
    """Register gates in optimizer/EMA and retain them in YOLO checkpoints."""

    def __init__(self, *args, enabled_filters=FILTER_NAMES, gate_init=0.5,
                 filter_normalization='none', **kwargs):
        self.enabled_filters = tuple(enabled_filters)
        self.gate_init = gate_init
        self.filter_normalization = filter_normalization
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(GatedDetectionModel(
            cfg or 'yolo11n.yaml', ch=self.data['channels'], nc=self.data['nc'], verbose=verbose,
            enabled_filters=self.enabled_filters, gate_init=self.gate_init,
            filter_normalization=getattr(self, 'filter_normalization', 'none')))
        if weights is not None:
            model.load(weights)
        return model
