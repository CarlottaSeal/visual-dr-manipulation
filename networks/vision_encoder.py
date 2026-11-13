import torch
import torch.nn as nn
import torchvision

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class SpatialSoftmax(nn.Module):
    """Per-channel expected (x, y) image coordinate -> 2C keypoint features."""

    def __init__(self, h, w):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("pos", torch.stack([xs.flatten(), ys.flatten()], dim=1))  # (HW, 2)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        b, c, h, w = x.shape
        attn = torch.softmax(x.flatten(2) / self.temperature, dim=-1)  # (B, C, HW)
        return (attn @ self.pos).flatten(1)  # (B, 2C)


class VisionEncoder(nn.Module):
    """ResNet-18 cut after conv4_x (layer3, stride 16) -> spatial softmax -> FC."""

    def __init__(self, img_size=128, out_dim=256, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        feat = img_size // 16
        self.keypoints = SpatialSoftmax(feat, feat)
        self.fc = nn.Sequential(nn.Linear(2 * 256, out_dim), nn.ELU())
        self.register_buffer("mean", _MEAN)
        self.register_buffer("std", _STD)

    def forward(self, rgb):
        # rgb: (B, H, W, 3) uint8 or float in [0, 1]
        x = rgb.permute(0, 3, 1, 2).float()
        if rgb.dtype == torch.uint8:
            x = x / 255.0
        x = (x - self.mean) / self.std
        return self.fc(self.keypoints(self.backbone(x)))


class VisionStudent(nn.Module):
    def __init__(self, proprio_dim, act_dim, img_size=128, feat_dim=256, hidden=(256, 128)):
        super().__init__()
        self.encoder = VisionEncoder(img_size, feat_dim)
        layers, d = [], feat_dim + proprio_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, act_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, rgb, proprio):
        return self.head(torch.cat([self.encoder(rgb), proprio], dim=-1))
