class LaplacianPyramid(nn.Module):


    def __init__(self):
        super().__init__()

    def forward(self, img_k, img_kp1):
        up = F.interpolate(
            img_kp1,
            size=img_k.shape[-2:],
            mode="bilinear",
            align_corners=True
        )
        return img_k - up


class CDE(nn.Module):


    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w + x


class LaplaceAttentionBlock(nn.Module):


    def __init__(self, f_ch, s_ch, out_ch):
        super().__init__()

        # Fk + Sk + Lk
        self.lfb_conv1 = nn.Sequential(
            nn.Conv2d(f_ch + s_ch + 3, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Uk + Lk
        self.lfb_conv2 = nn.Sequential(
            nn.Conv2d(out_ch + 3, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Dk + Lk
        self.cde_prep = nn.Sequential(
            nn.Conv2d(out_ch + 3, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        self.cde = CDE(out_ch)
        self.pred = nn.Conv2d(out_ch, 1, kernel_size=3, padding=1)

    def forward(self, Fk, Sk, Lk):

        H, W = Sk.shape[-2:]


        if Fk.shape[-2:] != (H, W):
            Fk = F.interpolate(
                Fk, size=(H, W),
                mode="bilinear",
                align_corners=False
            )

        # === 对齐 Lk ===
        if Lk.shape[-2:] != (H, W):
            Lk = F.interpolate(
                Lk, size=(H, W),
                mode="bilinear",
                align_corners=False
            )


        Uk = self.lfb_conv1(torch.cat([Fk, Sk, Lk], dim=1))
        Dk = self.lfb_conv2(torch.cat([Uk, Lk], dim=1))
        Ck = self.cde_prep(torch.cat([Dk, Lk], dim=1))
        Ok = self.cde(Ck)


        if Ok.shape[-2:] != (H, W):
            Ok = F.interpolate(
                Ok, size=(H, W),
                mode="bilinear",
                align_corners=False
            )

        return self.pred(Ok)


class LapPyramidDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        C6, C5, C4, C3, C2 = channels

        self.coarse = nn.Conv2d(C6, 1, 3, padding=1)
        self.lap = LaplacianPyramid()

        self.lam5 = LaplaceAttentionBlock(C6, C5, C5)
        self.lam4 = LaplaceAttentionBlock(C5, C4, C4)
        self.lam3 = LaplaceAttentionBlock(C4, C3, C3)
        self.lam2 = LaplaceAttentionBlock(C3, C2, C2)

    @staticmethod
    def align_like(x, ref):

        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(
                x,
                size=ref.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
        return x

    def forward(self, fd6, fd5, fd4, fd3, fd2, img_pyr):

        y6 = self.coarse(fd6)


        L5 = self.lap(img_pyr[4], img_pyr[5])
        L5 = self.align_like(L5, fd5)

        y5 = self.align_like(y6, fd5) + self.lam5(fd6, fd5, L5)


        L4 = self.lap(img_pyr[3], img_pyr[4])
        L4 = self.align_like(L4, fd4)

        y4 = self.align_like(y5, fd4) + self.lam4(fd5, fd4, L4)


        L3 = self.lap(img_pyr[2], img_pyr[3])
        L3 = self.align_like(L3, fd3)

        y3 = self.align_like(y4, fd3) + self.lam3(fd4, fd3, L3)


        L2 = self.lap(img_pyr[1], img_pyr[2])
        L2 = self.align_like(L2, fd2)

        y2 = self.align_like(y3, fd2) + self.lam2(fd3, fd2, L2)

        return y2


class RGBStructureEnhance(nn.Module):


    def __init__(self, channels=3, e_lambda=1e-4):
        super().__init__()


        self.dw = nn.Conv2d(
            channels, channels,
            kernel_size=5, padding=2,
            groups=channels, bias=False
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)


        self.e_lambda = e_lambda
        self.sigmoid = nn.Sigmoid()

    def simam(self, x):
        b, c, h, w = x.size()
        n = h * w - 1
        var = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = var / (4 * (var.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return self.sigmoid(y)

    def forward(self, x):

        out = self.dw(x)
        out = self.act(out)
        out = self.pw(out)


        attn = self.simam(out)
        out = out * attn


        return x + out


class LayerNorm2d(nn.Module):


    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x
