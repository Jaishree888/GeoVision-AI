"""LoveDA CNV-MUNet, extracted from the supplied notebook cells 22–34.
Model class definitions retained; notebook environment/training code omitted.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from mamba_ssm import Mamba
from einops import rearrange

class ConvNeXtStem(nn.Module):
    """
    Pretrained ConvNeXt-Tiny via timm. Returns 4 feature maps at strides 4→32.
    ConvNeXt-Tiny dims: [96, 192, 384, 768]
    """
    def __init__(self, name='convnext_tiny', pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            name, pretrained=pretrained,
            features_only=True, out_indices=(0,1,2,3))
        self.feat_dims = self.backbone.feature_info.channels()
        print(f'ConvNeXt : {name}  pretrained={pretrained}')
        print(f'Dims     : {self.feat_dims}  (strides 4/8/16/32)')

    def forward(self, x): return self.backbone(x)

    def freeze(self):
        for p in self.backbone.parameters(): p.requires_grad = False
        print('ConvNeXt frozen')

    def unfreeze(self):
        for p in self.backbone.parameters(): p.requires_grad = True
        print('ConvNeXt unfrozen')


class ConvNeXtMambaBridge(nn.Module):
    """
    Per-scale: DW-Conv 3×3 → BN → GELU → PW-Conv 1×1 → BN → GELU
                → Dropout2d → flatten → LayerNorm → (B, H*W, embed_dim)
    """
    def __init__(self, cnn_dims, embed_dim, dropout=0.1):
        super().__init__()
        self.projs = nn.ModuleList()
        for cin in cnn_dims:
            self.projs.append(nn.Sequential(
                nn.Conv2d(cin, cin,      3, padding=1, groups=cin, bias=False),
                nn.BatchNorm2d(cin), nn.GELU(),
                nn.Conv2d(cin, embed_dim, 1, bias=False),
                nn.BatchNorm2d(embed_dim), nn.GELU(),
                nn.Dropout2d(dropout),
            ))
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in cnn_dims])

    def forward(self, cnn_feats):
        tokens, sizes = [], []
        for i, feat in enumerate(cnn_feats):
            x = self.projs[i](feat)
            B, D, H, W = x.shape
            sizes.append((H, W))
            x = x.flatten(2).transpose(1, 2)
            tokens.append(self.norms[i](x))
        return tokens, sizes


class SS2D(nn.Module):
    """
    2-D Selective Scan — the core Vision Mamba primitive.

    Scans feature map in 4 spatial directions (→ ← ↓ ↑), each with its
    own independent Mamba SSM. The 4 outputs are merged by a learned
    linear projection, giving every token full 2-D spatial context.

    Unlike plain bidirectional Mamba (which only scans left↔right),
    SS2D captures both horizontal AND vertical spatial dependencies.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.dim      = dim
        self.norm     = nn.LayerNorm(dim)
        # Split input into 4 branches before scanning
        self.in_proj  = nn.Linear(dim, dim * 4, bias=False)
        # One independent Mamba SSM per scan direction
        self.ssm_r    = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)  # →
        self.ssm_l    = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)  # ←
        self.ssm_d    = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)  # ↓
        self.ssm_u    = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)  # ↑
        # Merge 4 direction outputs → dim
        self.out_proj = nn.Linear(dim * 4, dim, bias=False)
        self.drop     = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, H, W, C)  — spatial format
        B, H, W, C = x.shape
        xn = self.norm(x)                                       # pre-norm
        branches = self.in_proj(xn).chunk(4, dim=-1)           # 4 × (B,H,W,C)

        # ── → right scan  (standard row-major) ───────────────────────────
        y_r = self.ssm_r(branches[0].reshape(B, H*W, C))

        # ── ← left scan   (reversed row-major) ───────────────────────────
        seq_l = torch.flip(branches[1].reshape(B, H*W, C), [1])
        y_l   = torch.flip(self.ssm_l(seq_l), [1])

        # ── ↓ down scan   (col-major: transpose H↔W, scan, transpose back) ─
        seq_d = branches[2].permute(0, 2, 1, 3).contiguous().reshape(B, H*W, C)
        y_d   = self.ssm_d(seq_d).reshape(B, W, H, C).permute(0, 2, 1, 3).contiguous().reshape(B, H*W, C)

        # ── ↑ up scan     (reversed col-major) ───────────────────────────
        seq_u = torch.flip(
            branches[3].permute(0, 2, 1, 3).contiguous().reshape(B, H*W, C), [1])
        y_u   = torch.flip(self.ssm_u(seq_u), [1]).reshape(B, W, H, C).permute(0, 2, 1, 3).contiguous().reshape(B, H*W, C)

        # Merge all 4 directions and project back to dim
        merged = torch.cat([y_r, y_l, y_d, y_u], dim=-1)       # (B, H*W, 4C)
        out    = self.out_proj(merged).reshape(B, H, W, C)      # (B, H,  W,  C)
        return x + self.drop(out)                               # residual


class VSSBlock(nn.Module):
    """
    Vision State Space Block = SS2D + FFN with pre-norm.
    Standard building block of the Vision Mamba encoder.

    Input/output: (B, H, W, C)  — spatial tensor format
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2,
                 mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ss2d   = SS2D(dim, d_state, d_conv, expand, dropout)
        self.norm   = nn.LayerNorm(dim)
        hidden      = int(dim * mlp_ratio)
        self.ffn    = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (B, H, W, C)
        x = self.ss2d(x)                  # 4-direction SS2D + residual
        x = x + self.ffn(self.norm(x))    # FFN + residual
        return x


class WindowedSS2DLayer(nn.Module):
    """
    Windowed Vision Mamba layer for high-resolution scales.

    Applies SS2D inside local windows to manage token count, then
    runs a global SS2D pass for cross-window long-range context.

    Structure:
      [Normal window SS2D] → [Shifted window SS2D] → [Global SS2D]

    The window + shifted-window pair is the same design as Swin-T,
    but replaces multi-head attention with SS2D (4-direction scan).
    """
    def __init__(self, dim, window_size=8, depth=2,
                 d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.window_size = window_size

        # Normal-window VSSBlocks (no shift)
        self.normal_blocks = nn.ModuleList([
            VSSBlock(dim, d_state, d_conv, expand, dropout=dropout)
            for _ in range(max(depth // 2, 1))
        ])
        # Shifted-window VSSBlocks (shift = window_size // 2)
        self.shifted_blocks = nn.ModuleList([
            VSSBlock(dim, d_state, d_conv, expand, dropout=dropout)
            for _ in range(max(depth // 2, 1))
        ])
        # Global SS2D: one VSSBlock on full-res tokens for cross-window context
        self.global_block = VSSBlock(dim, d_state, d_conv, expand, dropout=dropout)

    def _partition(self, x):
        """Partition (B,H,W,C) into non-overlapping windows of window_size×window_size."""
        B, H, W, C = x.shape
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x.permute(0,3,1,2), (0,pad_w,0,pad_h)).permute(0,2,3,1)
        Hp, Wp = H + pad_h, W + pad_w
        x = x.view(B, Hp//ws, ws, Wp//ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)
        return x, (B, H, W, Hp, Wp)

    def _unpartition(self, x, info):
        """Reverse window partition back to (B, H, W, C)."""
        B, H, W, Hp, Wp = info
        ws = self.window_size
        x  = x.view(B, Hp//ws, Wp//ws, ws, ws, -1)
        x  = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
        return x[:, :H, :W, :].contiguous()

    def forward(self, x, H, W):
        # x: (B, H*W, C)  — token sequence format from bridge
        B, L, C = x.shape
        x2d = x.view(B, H, W, C)          # → spatial format for SS2D

        # ── Normal-window pass ────────────────────────────────────────────
        wins, info = self._partition(x2d)
        for blk in self.normal_blocks:
            wins = blk(wins)
        x2d = self._unpartition(wins, info)

        # ── Shifted-window pass ───────────────────────────────────────────
        shift = self.window_size // 2
        x2d_shifted = torch.roll(x2d, shifts=(-shift, -shift), dims=(1, 2))
        wins_s, info_s = self._partition(x2d_shifted)
        for blk in self.shifted_blocks:
            wins_s = blk(wins_s)
        x2d = torch.roll(self._unpartition(wins_s, info_s),
                         shifts=(shift, shift), dims=(1, 2))

        # ── Global SS2D pass ──────────────────────────────────────────────
        x2d = self.global_block(x2d)

        return x2d.view(B, H*W, C)        # → back to token sequence format


class SS2DLayer(nn.Module):
    """
    Full-resolution Vision Mamba layer for deep (low-resolution) scales.

    Runs N × VSSBlock directly on the full spatial feature map.
    No windowing — at stride 16/32 the map is small enough for
    full SS2D to be efficient (256–1024 tokens).

    Input/output: (B, H*W, C) token sequence (converted internally to spatial)
    """
    def __init__(self, dim, depth=2, d_state=16, d_conv=4,
                 expand=2, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            VSSBlock(dim, d_state, d_conv, expand, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, x, H, W):
        # x: (B, H*W, C) — convert to spatial, apply SS2D blocks, convert back
        B, L, C = x.shape
        x2d = x.view(B, H, W, C)          # → (B, H, W, C) for SS2D
        for blk in self.blocks:
            x2d = blk(x2d)                 # each block: SS2D + FFN
        return x2d.view(B, H*W, C)         # → token sequence


class BidirectionalMambaLayer(nn.Module):
    """Gated bidirectional 1-D Mamba — used in CrossScan Bottleneck and Decoder."""
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.norm      = nn.LayerNorm(dim)
        self.mamba_fwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.gate      = nn.Linear(dim, dim, bias=True)
        self.drop      = nn.Dropout(dropout)

    def forward(self, x):
        res = x; xn = self.norm(x)
        fwd = self.mamba_fwd(xn)
        bwd = torch.flip(self.mamba_bwd(torch.flip(xn, [1])), [1])
        g   = torch.sigmoid(self.gate(fwd + bwd))
        return res + self.drop(g * fwd + (1 - g) * bwd)


class MambaBlock(nn.Module):
    """Stack of BidirMamba layers — used in Decoder."""
    def __init__(self, dim, depth=2, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            BidirectionalMambaLayer(dim, d_state, d_conv, expand, dropout)
            for _ in range(depth)
        ])
    def forward(self, x):
        for l in self.layers: x = l(x)
        return x


class CrossScanMambaBottleneck(nn.Module):
    """Row BiMamba + Col BiMamba, cross-fused. Deep compression stage."""
    def __init__(self, dim, depth=4, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        half = max(depth // 2, 1)
        self.row_layers = nn.ModuleList([
            BidirectionalMambaLayer(dim, d_state, d_conv, expand, dropout)
            for _ in range(half)])
        self.col_layers = nn.ModuleList([
            BidirectionalMambaLayer(dim, d_state, d_conv, expand, dropout)
            for _ in range(half)])
        self.fuse = nn.Linear(dim * 2, dim)

    def forward(self, x):
        B, L, C = x.shape
        H = W = int(L**0.5)
        x_row = x
        for l in self.row_layers: x_row = l(x_row)
        x_col = x.view(B,H,W,C).permute(0,2,1,3).contiguous().view(B,L,C)
        for l in self.col_layers: x_col = l(x_col)
        x_col = x_col.view(B,W,H,C).permute(0,2,1,3).contiguous().view(B,L,C)
        return self.fuse(torch.cat([x_row, x_col], dim=-1))


class ConvNeXtVisionMambaUNet(nn.Module):
    """
    ConvNeXt Stem → Vision Mamba Encoder → CrossScan Bottleneck → Mamba Decoder

    Encoder uses Vision Mamba (SS2D) throughout:
      - Shallow scales (0,1): WindowedSS2DLayer  (windowed + shifted + global SS2D)
      - Deep scales   (2,3): SS2DLayer           (full-resolution SS2D)

    Everything else identical to the ConvNeXt+Mamba notebook:
      - ConvNeXtMambaBridge, CrossScanMambaBottleneck, MambaBlock decoder,
        concat skip connections, deep supervision aux head, PatchExpand upsample.
    """
    def __init__(self,
                 backbone            = 'convnext_tiny',
                 backbone_pretrained = True,
                 num_classes         = 7,
                 embed_dim           = 96,
                 depths              = (2, 4, 6, 2),
                 d_state             = 16,
                 d_conv              = 4,
                 expand              = 2,
                 window_size         = 8,
                 dropout             = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim   = embed_dim
        self.num_layers  = len(depths)

        # ── ① ConvNeXt Stem ───────────────────────────────────────────────
        self.stem    = ConvNeXtStem(backbone, backbone_pretrained)
        cnn_dims     = self.stem.feat_dims

        # ── ② CNN → Mamba Bridge ──────────────────────────────────────────
        self.bridge  = ConvNeXtMambaBridge(cnn_dims, embed_dim, dropout)

        # ── ③ Vision Mamba Encoder ─────────────────────────────────────────
        # Shallow scales (0,1) → WindowedSS2DLayer  (high-res: 128×128, 64×64)
        # Deep scales   (2,3) → SS2DLayer           (low-res:   32×32, 16×16)
        self.encoder_layers = nn.ModuleList()
        for i in range(self.num_layers):
            if i < 2:
                self.encoder_layers.append(
                    WindowedSS2DLayer(
                        dim=embed_dim, window_size=window_size,
                        depth=depths[i], d_state=d_state,
                        d_conv=d_conv, expand=expand, dropout=dropout))
            else:
                self.encoder_layers.append(
                    SS2DLayer(
                        dim=embed_dim, depth=depths[i],
                        d_state=d_state, d_conv=d_conv,
                        expand=expand, dropout=dropout))

        # ── ④ CrossScan Bottleneck ─────────────────────────────────────────
        self.bottleneck = CrossScanMambaBottleneck(
            embed_dim, depth=depths[-1],
            d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)

        # Deep supervision auxiliary head on bottleneck output
        self.aux_head = nn.Linear(embed_dim, num_classes)

        # ── ⑤ Decoder: 3 upsample stages (scale 3→2→1→0) ──────────────────
        self.upsample_layers = nn.ModuleList()
        self.skip_projs      = nn.ModuleList()
        self.decoder_layers  = nn.ModuleList()

        for i in range(self.num_layers - 1):
            # Pixel-shuffle upsample: Linear(C → 4C)
            self.upsample_layers.append(
                nn.Linear(embed_dim, embed_dim * 4, bias=False))
            # Concat skip + upsampled → embed_dim
            self.skip_projs.append(nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim, bias=False),
                nn.LayerNorm(embed_dim), nn.GELU(),
            ))
            # Bidirectional Mamba decode blocks
            self.decoder_layers.append(
                MambaBlock(embed_dim, depths[self.num_layers-2-i],
                           d_state, d_conv, expand, dropout))

        # ── ⑥ Final Head ──────────────────────────────────────────────────
        self.final_expand = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim//2, 2, stride=2),
            nn.BatchNorm2d(embed_dim//2), nn.GELU(),
            nn.ConvTranspose2d(embed_dim//2, embed_dim//4, 2, stride=2),
            nn.BatchNorm2d(embed_dim//4), nn.GELU(),
        )
        self.seg_head = nn.Conv2d(embed_dim//4, num_classes, 1)
        self._init_new_weights()

    def _init_new_weights(self):
        for module in [self.bridge, self.encoder_layers, self.bottleneck,
                       self.aux_head, self.upsample_layers, self.skip_projs,
                       self.decoder_layers, self.final_expand, self.seg_head]:
            for m in (module.modules() if hasattr(module,'modules') else [module]):
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None: nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                    nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                    if m.bias is not None: nn.init.zeros_(m.bias)

    def backbone_parameters(self):
        return list(self.stem.parameters())

    def new_parameters(self):
        return (list(self.bridge.parameters())        +
                list(self.encoder_layers.parameters()) +
                list(self.bottleneck.parameters())    +
                list(self.aux_head.parameters())      +
                list(self.upsample_layers.parameters())+
                list(self.skip_projs.parameters())    +
                list(self.decoder_layers.parameters()) +
                list(self.final_expand.parameters())  +
                list(self.seg_head.parameters()))

    def forward(self, x):
        B, C, H, W = x.shape

        # ① ConvNeXt stem
        cnn_feats = self.stem(x)

        # ② Bridge → token sequences
        tokens, sizes = self.bridge(cnn_feats)

        # ③ Vision Mamba Encoder — refine each scale, save skips
        skips      = []
        enc_tokens = []
        for i in range(self.num_layers):
            Hi, Wi = sizes[i]
            t = self.encoder_layers[i](tokens[i], Hi, Wi)
            enc_tokens.append(t)
            if i < self.num_layers - 1:
                skips.append((t, Hi, Wi))

        # ④ CrossScan Bottleneck on deepest scale
        H_btl, W_btl = sizes[-1]
        x_dec = self.bottleneck(enc_tokens[-1])

        # Deep supervision auxiliary output (training only)
        aux_out = None
        if self.training:
            aux = self.aux_head(x_dec)
            aux = aux.permute(0,2,1).view(B, self.num_classes, H_btl, W_btl)
            aux_out = F.interpolate(aux, (H,W), mode='bilinear', align_corners=False)

        # ⑤ Decoder — upsample + skip fusion + MambaBlock
        cur_H, cur_W = H_btl, W_btl
        for i in range(self.num_layers - 1):
            B2, L2, C2 = x_dec.shape
            # Pixel-shuffle 2× upsample
            x_exp = self.upsample_layers[i](x_dec)       # (B, L, 4C)
            x_exp = x_exp.view(B2, cur_H, cur_W, 4*C2)
            x_exp = rearrange(x_exp,
                'b h w (p1 p2 c)->b (h p1)(w p2) c', p1=2, p2=2, c=C2)
            cur_H, cur_W = cur_H*2, cur_W*2
            x_exp = x_exp.view(B2, cur_H*cur_W, C2)
            # Concat skip from encoder
            skip_x, _, _ = skips[-(i+1)]
            x_dec = self.skip_projs[i](torch.cat([x_exp, skip_x], dim=-1))
            x_dec = self.decoder_layers[i](x_dec)

        # ⑥ Final head
        x_dec = x_dec.view(B, cur_H, cur_W, self.embed_dim).permute(0,3,1,2)
        out   = self.seg_head(self.final_expand(x_dec))
        if out.shape[2:] != (H, W):
            out = F.interpolate(out, (H,W), mode='bilinear', align_corners=False)

        if self.training and aux_out is not None:
            return out, aux_out
        return out

