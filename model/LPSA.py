class LPSA(nn.Module):


    def __init__(self, dim, drop_path=0.1):
        super().__init__()

        assert dim % 4 == 0

        # Stage 1: 1/4 channels - 3x3
        self.norm1 = LayerNorm2d(dim // 4)
        self.attn1 = nn.Sequential(
            nn.Conv2d(dim // 4, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim // 4, 3, padding=1, groups=dim // 4)
        )
        self.value1 = nn.Conv2d(dim // 4, dim // 4, 1)
        self.gate1 = nn.Conv2d(dim // 4, dim // 4, 1)
        self.prep1 = nn.Conv2d(dim // 4, dim // 4, 1)
        self.conv3_1 = nn.Conv2d(dim // 4, dim // 4, 3, padding=1, groups=dim // 4)

        # Stage 2: 1/2 channels - 5x5
        self.norm2 = LayerNorm2d(dim // 2)
        self.attn2 = nn.Sequential(
            nn.Conv2d(dim // 2, dim // 2, 1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim // 2, 5, padding=2, groups=dim // 2)
        )
        self.value2 = nn.Conv2d(dim // 2, dim // 2, 1)
        self.gate2 = nn.Conv2d(dim // 2, dim // 2, 1)
        self.prep2 = nn.Conv2d(dim // 4, dim // 4, 1)
        self.conv3_2 = nn.Conv2d(dim // 4, dim // 4, 3, padding=1, groups=dim // 4)
        self.proj2 = nn.Conv2d(dim // 2, dim // 4, 1)

        # Stage 3: 3/4 channels - 7x7
        self.norm3 = LayerNorm2d(dim * 3 // 4)
        self.attn3 = nn.Sequential(
            nn.Conv2d(dim * 3 // 4, dim * 3 // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim * 3 // 4, dim * 3 // 4, 7, padding=3, groups=dim * 3 // 4)
        )
        self.value3 = nn.Conv2d(dim * 3 // 4, dim * 3 // 4, 1)
        self.gate3 = nn.Conv2d(dim * 3 // 4, dim * 3 // 4, 1)
        self.prep3 = nn.Conv2d(dim // 4, dim // 4, 1)
        self.conv3_3 = nn.Conv2d(dim // 4, dim // 4, 3, padding=1, groups=dim // 4)
        self.proj3 = nn.Conv2d(dim * 3 // 4, dim // 4, 1)  # 保留定义（不使用）

        # Final
        self.final_norm = LayerNorm2d(dim)
        self.final_proj = nn.Conv2d(dim, dim, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        identity = x
        x_chunks = torch.split(x, x.shape[1] // 4, dim=1)

        # Stage 1: 3x3
        x1 = self.norm1(x_chunks[0])
        attn1 = self.attn1(x1)
        val1 = self.value1(x1)
        gated1 = self.gate1(attn1 * val1)

        x2_prep = self.conv3_1(self.prep1(x_chunks[1]))
        x2_prep = x2_prep + attn1
        x_half = torch.cat([x2_prep, gated1], dim=1)

        # Stage 2: 5x5
        x_half = self.norm2(x_half)
        attn2 = self.attn2(x_half)
        val2 = self.value2(x_half)
        gated2 = self.gate2(attn2 * val2)

        x3_prep = self.conv3_2(self.prep2(x_chunks[2]))
        x3_prep = x3_prep + self.proj2(attn2)
        x_three_quarter = torch.cat([x3_prep, gated2], dim=1)

        # Stage 3: 7x7
        x_three_quarter = self.norm3(x_three_quarter)
        attn3 = self.attn3(x_three_quarter)
        val3 = self.value3(x_three_quarter)
        gated3 = self.gate3(attn3 * val3)


        x4_prep = self.conv3_3(self.prep3(x_chunks[3]))

        x_out = torch.cat([x4_prep, gated3], dim=1)

        # Final
        x_out = self.final_norm(x_out)
        x_out = self.final_proj(x_out)

        return identity + self.drop_path(self.gamma[:, None, None] * x_out)