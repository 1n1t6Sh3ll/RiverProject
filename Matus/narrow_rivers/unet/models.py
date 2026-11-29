"""
The three per-cell fraction models compared in train_unet.py (--arch).

All take the whole VIIRS image (cin bands, H x W cells) and return cout logits
per cell at the same H x W; softmax over the classes gives the fractions.
H and W must be divisible by 4 for the two encoder models (the box is 132 x 80).

  unet    U-Net, 3 levels (two poolings) -- the model used since exp00
  unetpp  U-Net++ (Zhou et al. 2018), same 3 levels and widths, nested dense
          skip connections, no deep supervision
  cnn     plain 2D CNN: a stack of 3x3 conv blocks at full resolution, no
          pooling; sees a (2 * depth + 1)-cell neighbourhood
"""

ARCHS = ("unet", "unetpp", "cnn")


def build(torch, arch, cin, cout, w=16, p_drop=0.1, cnn_depth=4):
    nn = torch.nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                             nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
            self.pool = nn.MaxPool2d(2)
            self.u2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
            self.d2 = block(4 * w, 2 * w)
            self.u1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
            self.d1 = block(2 * w, w)
            self.drop = nn.Dropout2d(p_drop)
            self.out = nn.Conv2d(w, cout, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.drop(self.e3(self.pool(e2)))
            d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
            return self.out(self.drop(d1))

    class UNetPP(nn.Module):
        """Nodes X[i][j]: i = depth (0 full res), j = position along the skip path.
        X[i][j] = block(cat(X[i][0..j-1], up(X[i+1][j-1])))."""
        def __init__(self):
            super().__init__()
            c = [w, 2 * w, 4 * w]
            self.pool = nn.MaxPool2d(2)
            self.x00, self.x10, self.x20 = block(cin, c[0]), block(c[0], c[1]), block(c[1], c[2])
            self.up10 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
            self.up20 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
            self.up11 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
            self.x01 = block(2 * c[0], c[0])          # X00 + up(X10)
            self.x11 = block(2 * c[1], c[1])          # X10 + up(X20)
            self.x02 = block(3 * c[0], c[0])          # X00 + X01 + up(X11)
            self.drop = nn.Dropout2d(p_drop)
            self.out = nn.Conv2d(c[0], cout, 1)

        def forward(self, x):
            x00 = self.x00(x)
            x10 = self.x10(self.pool(x00))
            x20 = self.drop(self.x20(self.pool(x10)))
            x01 = self.x01(torch.cat([x00, self.up10(x10)], 1))
            x11 = self.x11(torch.cat([x10, self.up20(x20)], 1))
            x02 = self.x02(torch.cat([x00, x01, self.up11(x11)], 1))
            return self.out(self.drop(x02))

    class PlainCNN(nn.Module):
        def __init__(self):
            super().__init__()
            layers, a = [], cin
            for _ in range(cnn_depth):
                layers += [nn.Conv2d(a, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(inplace=True)]
                a = 2 * w
            self.body = nn.Sequential(*layers)
            self.drop = nn.Dropout2d(p_drop)
            self.out = nn.Conv2d(a, cout, 1)

        def forward(self, x):
            return self.out(self.drop(self.body(x)))

    if arch == "unet":
        return UNet()
    if arch == "unetpp":
        return UNetPP()
    if arch == "cnn":
        return PlainCNN()
    raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")
