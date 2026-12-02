"""U-Net that maps a moire image to per-pixel twist/strain AND an uncertainty
(heteroscedastic Gaussian: mean + log-variance per output channel)."""
import torch
import torch.nn as nn


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


class MoireUNet(nn.Module):
    def __init__(self, c=16, n_out=4, in_ch=1, residual=False):
        super().__init__()
        self.n_out = n_out
        self.residual = residual   # predict a correction to the GPA input channels
        self.e1, self.e2, self.e3 = block(in_ch, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.mid = block(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2); self.d3 = block(8 * c, 4 * c)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2); self.d2 = block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2);     self.d1 = block(2 * c, c)
        self.head = nn.Conv2d(c, 2 * n_out, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        m = self.mid(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(m), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        out = self.head(d1)
        mu, logvar = out[:, :self.n_out], out[:, self.n_out:].clamp(-12, 6)
        if self.residual:
            mu = mu + x[:, 1:1 + self.n_out]
        return mu, logvar


def gaussian_nll(mu, logvar, y):
    return 0.5 * (logvar + (y - mu) ** 2 / logvar.exp()).mean()


def gpa_channels(imgs, sigma=2.0):
    """Hybrid input: image + normalized GPA maps (physics prior for orientation)."""
    import numpy as np
    from .gpa import gpa
    from .simulate import T_MEAN, T_STD
    out = np.zeros((len(imgs), 5) + imgs.shape[-2:], np.float32)
    for i, im in enumerate(imgs):
        out[i, 0] = im
        g = (gpa(im, sigma) - T_MEAN[:, None, None]) / T_STD[:, None, None]
        out[i, 1:] = np.clip(np.nan_to_num(g), -6, 6)
    return out
