"""IA-YOLO-inspired preprocessing for Ultralytics 8.4.208 (no defogging).

Architecture reference: https://github.com/wenyyu/Image-Adaptive-YOLO
Independent PyTorch implementation; bounded/identity parameterization is an adaptation.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer


class AdaptiveEnhancement(nn.Module):
    """Predict 14 image-wide controls, then apply WB, gamma, tone, contrast, unsharp.

    Input/output: floating BCHW RGB in [0, 1]. Filters preserve spatial coordinates.
    Negative unsharp strength permits mild smoothing; zero is the identity.
    """
    def __init__(self):
        super().__init__()
        layers = []
        channels = [3, 16, 32, 32, 32, 32]
        for cin, cout in zip(channels, channels[1:]):
            layers.extend([nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.LeakyReLU(0.1)])
        self.features = nn.Sequential(*layers)
        self.hidden = nn.Linear(2048, 64)
        self.head = nn.Linear(64, 14)
        # Identity initially. The head gets gradients first; feature layers follow
        # after the first optimizer update, because the head starts with zero weights.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('luma', torch.tensor([0.27, 0.67, 0.06]).view(1, 3, 1, 1))
        grid = torch.arange(-12, 13, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (grid / 5).square())
        self.register_buffer('blur_kernel', kernel / kernel.sum())

    def controls(self, image):
        small = F.interpolate(image, size=(256, 256), mode='bilinear', align_corners=False)
        small = small.to(self.features[0].weight.dtype)
        raw = self.head(F.leaky_relu(self.hidden(self.features(small).flatten(1)), 0.1)).float()
        gains = torch.exp(0.2 * torch.tanh(raw[:, :3]))
        gains = gains / (gains * self.luma.float().flatten()).sum(1, keepdim=True)
        return {
            'white_balance': gains,
            'gamma': torch.exp(math.log(1.5) * torch.tanh(raw[:, 3:4])),
            'tone_slopes': torch.exp(math.log(2) * torch.tanh(raw[:, 4:12])),
            'contrast': 0.5 * torch.tanh(raw[:, 12:13]),
            'sharpen': 0.5 * torch.tanh(raw[:, 13:14]),
        }

    def apply_controls(self, image, controls):
        # Float32 filters avoid pow/division instability under CUDA AMP and FP16 validation.
        dtype = image.dtype
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = image.float()
            x = (x * controls['white_balance'].float()[:, :, None, None]).clamp(0, 1)
            gamma = controls['gamma'].float()[:, :, None, None]
            # Preserve exact black while keeping pow's derivative finite.
            x = torch.where(x > 0, x.clamp_min(1e-7).pow(gamma), x)
            slopes = controls['tone_slopes'].float()
            slopes = slopes / slopes.mean(1, keepdim=True)
            # Residual piecewise-linear curve: equal slopes are exactly identity.
            tone = x
            for i in range(8):
                tone = tone + (x - i / 8).clamp(0, 1 / 8) * (slopes[:, i, None, None, None] - 1)
            x = tone.clamp(0, 1)
            lum = (x * self.luma.float()).sum(1, keepdim=True)
            curved = 0.5 - 0.5 * torch.cos(math.pi * lum)
            contrast_image = x * (curved / lum.clamp_min(1e-7))
            x = (x + controls['contrast'].float()[:, :, None, None] * (contrast_image - x)).clamp(0, 1)
            # Separable Gaussian unsharp mask, sigma=5, radius=12.
            k = self.blur_kernel.float()
            blurred = F.conv2d(F.pad(x, (12, 12, 0, 0), mode='reflect'),
                               k.view(1, 1, 1, 25).expand(3, 1, 1, 25), groups=3)
            blurred = F.conv2d(F.pad(blurred, (0, 0, 12, 12), mode='reflect'),
                               k.view(1, 1, 25, 1).expand(3, 1, 25, 1), groups=3)
            x = x + controls['sharpen'].float()[:, :, None, None] * (x - blurred)
            return x.clamp(0, 1).to(dtype)

    def forward(self, image):
        return self.apply_controls(image, self.controls(image))


class AdaptiveDetectionModel(DetectionModel):
    def __init__(self, cfg='yolo11n.yaml', ch=3, nc=None, verbose=True):
        if ch != 3:
            raise ValueError('Adaptive preprocessing requires three-channel RGB images.')
        # Base construction probes detector strides before enhancement exists.
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.enhancement = AdaptiveEnhancement()

    def predict(self, x, profile=False, augment=False, embed=None):
        if hasattr(self, 'enhancement'):
            x = self.enhancement(x)
        return super().predict(x, profile=profile, augment=augment, embed=embed)


class AdaptiveDetectionTrainer(DetectionTrainer):
    """Preserve detector state_dict names and include enhancement in optimizer/EMA."""
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(AdaptiveDetectionModel(
            cfg or 'yolo11n.yaml', ch=self.data['channels'], nc=self.data['nc'], verbose=verbose))
        if weights is not None:
            model.load(weights)
        return model
