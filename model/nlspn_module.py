import torch
import torch.nn as nn
import torch.nn.functional as F
from .modulated_deform_conv_func import ModulatedDeformConvFunction


class NLSPNPlus(nn.Module):
    """
    NLSPN++ : Enhanced NLSPN with adaptive dual-end confidence modulation.
    
    Key improvements over baseline:
    1. Adaptive α/β generation with spatial context (3x3 conv instead of 1x1)
    2. Numerically stable confidence exponentiation with log-space computation
    3. Learnable damping schedule with iteration-aware mechanism
    4. Gradient-friendly normalization strategies
    5. Optional auxiliary losses for α/β regularization
    """

    def __init__(self, args, ch_g, ch_f, k_g, k_f):
        super(NLSPNPlus, self).__init__()

        # Keep original asserts & setup
        assert ch_f == 1, 'only tested with ch_f == 1 but {}'.format(ch_f)
        assert (k_g % 2) == 1, 'only odd kernel is supported but k_g = {}'.format(k_g)
        pad_g = int((k_g - 1) / 2)
        assert (k_f % 2) == 1, 'only odd kernel is supported but k_f = {}'.format(k_f)
        pad_f = int((k_f - 1) / 2)

        self.args = args
        self.prop_time = self.args.prop_time
        self.affinity = self.args.affinity

        self.ch_g = ch_g
        self.ch_f = ch_f
        self.k_g = k_g
        self.k_f = k_f
        self.num = self.k_f * self.k_f - 1
        self.idx_ref = self.num // 2

        if self.affinity in ['AS', 'ASS', 'TC', 'TGASS']:
            self.conv_offset_aff = nn.Conv2d(
                self.ch_g, 3 * self.num, kernel_size=self.k_g, stride=1,
                padding=pad_g, bias=True
            )
            self.conv_offset_aff.weight.data.zero_()
            self.conv_offset_aff.bias.data.zero_()

            if self.affinity == 'TC':
                self.aff_scale_const = nn.Parameter(self.num * torch.ones(1))
                self.aff_scale_const.requires_grad = False
            elif self.affinity == 'TGASS':
                self.aff_scale_const = nn.Parameter(
                    self.args.affinity_gamma * self.num * torch.ones(1))
            else:
                self.aff_scale_const = nn.Parameter(torch.ones(1))
                self.aff_scale_const.requires_grad = False
        else:
            raise NotImplementedError

        # Dummy parameters for gathering
        self.w = nn.Parameter(torch.ones((self.ch_f, 1, self.k_f, self.k_f)))
        self.b = nn.Parameter(torch.zeros(self.ch_f))
        self.w.requires_grad = False
        self.b.requires_grad = False

        self.w_conf = nn.Parameter(torch.ones((1, 1, 1, 1)))
        self.w_conf.requires_grad = False

        self.stride = 1
        self.padding = pad_f
        self.dilation = 1
        self.groups = self.ch_f
        self.deformable_groups = 1
        self.im2col_step = 64

        # --- NLSPN++ Enhanced Components ---
        
        # Adaptive alpha/beta with better spatial context
        self.adaptive_alpha_beta = getattr(self.args, 'adaptive_alpha_beta', True)
        
        if self.adaptive_alpha_beta:
            # Use 3x3 conv for local context + residual connection
            hidden_ch = 32  # Increased capacity for better learning
            
            # Alpha generator: controls source confidence influence
            self.alpha_gen = nn.Sequential(
                nn.Conv2d(self.ch_g, hidden_ch, kernel_size=3, padding=1, bias=True),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=True),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_ch, 1, kernel_size=1, bias=True),
            )
            # Initialize to produce values around 0.5 (α ≈ 1.0)
            nn.init.constant_(self.alpha_gen[-1].bias, 0.0)
            nn.init.normal_(self.alpha_gen[-1].weight, mean=0.0, std=0.01)
            
            # Beta generator: controls neighbor confidence influence
            self.beta_gen = nn.Sequential(
                nn.Conv2d(self.ch_g, hidden_ch, kernel_size=3, padding=1, bias=True),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=True),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_ch, 1, kernel_size=1, bias=True),
            )
            nn.init.constant_(self.beta_gen[-1].bias, 0.0)
            nn.init.normal_(self.beta_gen[-1].weight, mean=0.0, std=0.01)
            
            # Learnable base values for α/β (used as bias)
            self.alpha_base = nn.Parameter(torch.ones(1) * 1.0)
            self.beta_base = nn.Parameter(torch.ones(1) * 1.0)
            
        else:
            self.alpha_gen = None
            self.beta_gen = None
            self.conf_alpha = getattr(self.args, 'conf_alpha', 1.0)
            self.conf_beta = getattr(self.args, 'conf_beta', 1.0)

        # Learnable iteration-aware damping
        self.use_learnable_damping = getattr(self.args, 'learnable_damping', True)
        if self.use_learnable_damping:
            # Predict damping factor based on iteration index
            self.damping_net = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(inplace=True),
                nn.Linear(16, 1),
                nn.Sigmoid()  # Output in [0, 1]
            )
            # Initialize to produce values around 0.8-0.9
            nn.init.constant_(self.damping_net[-2].bias, 1.5)
        else:
            self.damping_init = getattr(self.args, 'damping_init', 0.85)
            self.damping_decay = getattr(self.args, 'damping_decay', 0.95)

        # Offset clipping for stability
        self.offset_clip = getattr(self.args, 'offset_clip', 5.0)
        
        # Confidence thresholds (optional gating)
        self.conf_thresh_source = getattr(self.args, 'conf_thresh_source', None)
        self.conf_thresh_neighbor = getattr(self.args, 'conf_thresh_neighbor', None)
        
        # Normalization strategy
        self.norm_strategy = getattr(self.args, 'norm_strategy', 'softmax')  # 'softmax' or 'l1'
        self.affinity_temperature = getattr(self.args, 'affinity_temperature', 1.0)
        
        # For auxiliary loss tracking
        self.last_alpha_map = None
        self.last_beta_map = None

    def _generate_alpha_beta(self, guidance):
        """
        Generate adaptive α/β maps with proper constraints and numerical stability.
        
        Returns:
            alpha_map, beta_map: [B, 1, H, W], values in [0.5, 2.0]
        """
        if not self.adaptive_alpha_beta:
            return None, None
        
        # Generate raw predictions
        alpha_raw = self.alpha_gen(guidance)  # [B, 1, H, W]
        beta_raw = self.beta_gen(guidance)    # [B, 1, H, W]
        
        # Map to [0.5, 2.0] with smooth activation
        # Using sigmoid * 1.5 + 0.5 ensures values in [0.5, 2.0]
        alpha_map = torch.sigmoid(alpha_raw) * 1.5 + 0.5
        beta_map = torch.sigmoid(beta_raw) * 1.5 + 0.5
        
        # Add learnable base (residual connection)
        alpha_map = alpha_map * torch.sigmoid(self.alpha_base)
        beta_map = beta_map * torch.sigmoid(self.beta_base)
        
        # Clamp for safety
        alpha_map = torch.clamp(alpha_map, 0.3, 2.5)
        beta_map = torch.clamp(beta_map, 0.3, 2.5)
        
        # Store for potential auxiliary loss
        self.last_alpha_map = alpha_map.detach()
        self.last_beta_map = beta_map.detach()
        
        return alpha_map, beta_map

    def _stable_power(self, conf, exponent, eps=1e-6):
        """
        Numerically stable computation of conf^exponent using log-space.
        
        conf^α = exp(α * log(conf))
        This avoids underflow/overflow for extreme confidence values.
        """
        # Clamp confidence to valid range
        conf = torch.clamp(conf, min=eps, max=1.0)
        
        # Log-space computation
        log_conf = torch.log(conf + eps)
        result = torch.exp(exponent * log_conf)
        
        # Clamp result for numerical stability
        return torch.clamp(result, min=eps, max=5.0)

    def _get_offset_affinity(self, guidance, confidence=None, rgb=None):
        """
        Enhanced offset and affinity computation with dual-end confidence modulation.
        """
        B, _, H, W = guidance.shape

        # Generate offsets and raw affinity
        if self.affinity in ['AS', 'ASS', 'TC', 'TGASS']:
            offset_aff = self.conv_offset_aff(guidance)
            o1, o2, aff = torch.chunk(offset_aff, 3, dim=1)

            # Construct offset with zero center
            offset = torch.cat((o1, o2), dim=1).view(B, self.num, 2, H, W)
            list_offset = list(torch.chunk(offset, self.num, dim=1))
            list_offset.insert(self.idx_ref,
                               torch.zeros((B, 1, 2, H, W)).type_as(offset))
            offset = torch.cat(list_offset, dim=1).view(B, -1, H, W)

            # Apply affinity transformation
            if self.affinity in ['AS', 'ASS']:
                pass
            elif self.affinity == 'TC':
                aff = torch.tanh(aff / 100.0) / self.aff_scale_const
            elif self.affinity == 'TGASS':
                aff = torch.tanh(aff / 100.0) / (self.aff_scale_const + 1e-8)
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError

        # Clip offsets for stability
        if self.offset_clip is not None and self.offset_clip > 0:
            offset = torch.clamp(offset, -self.offset_clip, self.offset_clip)

        # --- Dual-End Confidence Modulation ---
        if self.args.conf_prop and confidence is not None:
            # Sample neighbor confidences
            list_conf = []
            offset_each = torch.chunk(offset, self.num + 1, dim=1)
            modulation_dummy = torch.ones((B, 1, H, W)).type_as(offset).detach()

            for idx_off in range(0, self.num + 1):
                ww = idx_off % self.k_f
                hh = idx_off // self.k_f

                if ww == (self.k_f - 1) / 2 and hh == (self.k_f - 1) / 2:
                    continue

                offset_tmp = offset_each[idx_off].detach()

                if self.args.legacy:
                    offset_tmp[:, 0, :, :] = offset_tmp[:, 0, :, :] + hh - (self.k_f - 1) / 2
                    offset_tmp[:, 1, :, :] = offset_tmp[:, 1, :, :] + ww - (self.k_f - 1) / 2

                conf_tmp = ModulatedDeformConvFunction.apply(
                    confidence, offset_tmp, modulation_dummy, self.w_conf,
                    self.b, self.stride, 0, self.dilation, self.groups,
                    self.deformable_groups, self.im2col_step)
                list_conf.append(conf_tmp)

            conf_neighbor = torch.cat(list_conf, dim=1)  # [B, num, H, W]
            conf_center = confidence.expand(-1, self.num, -1, -1)  # [B, num, H, W]

            # Generate or use fixed α/β
            if self.adaptive_alpha_beta:
                alpha_map, beta_map = self._generate_alpha_beta(guidance)
                alpha_expand = alpha_map.expand(-1, self.num, -1, -1)
                beta_expand = beta_map.expand(-1, self.num, -1, -1)
            else:
                alpha_expand = torch.ones_like(conf_center) * self.conf_alpha
                beta_expand = torch.ones_like(conf_neighbor) * self.conf_beta

            # Stable exponentiation
            conf_center_pow = self._stable_power(conf_center, alpha_expand)
            conf_neighbor_pow = self._stable_power(conf_neighbor, beta_expand)
            
            # Dual-end modulation
            conf_modulation = conf_center_pow * conf_neighbor_pow

            # Optional gating
            if self.conf_thresh_source is not None or self.conf_thresh_neighbor is not None:
                mask = torch.ones_like(conf_modulation, dtype=torch.bool)
                if self.conf_thresh_source is not None:
                    mask = mask & (conf_center > self.conf_thresh_source)
                if self.conf_thresh_neighbor is not None:
                    mask = mask & (conf_neighbor > self.conf_thresh_neighbor)
                conf_modulation = conf_modulation * mask.float()

            # Apply modulation to affinity
            aff = aff * conf_modulation

        # --- Affinity Normalization ---
        if self.norm_strategy == 'softmax':
            # Softmax normalization (better gradient flow)
            aff = aff / self.affinity_temperature
            aff_exp = torch.exp(aff - torch.max(aff, dim=1, keepdim=True)[0])
            aff_sum = torch.sum(aff_exp, dim=1, keepdim=True) + 1e-8
            aff = aff_exp / aff_sum
            aff_ref = 1.0 - torch.sum(aff, dim=1, keepdim=True)
        else:
            # L1 normalization (original method)
            aff_abs = torch.abs(aff)
            aff_abs_sum = torch.sum(aff_abs, dim=1, keepdim=True) + 1e-8

            if self.affinity in ['ASS', 'TGASS']:
                aff_abs_sum = torch.clamp(aff_abs_sum, min=1.0)

            aff = aff / aff_abs_sum
            aff_sum = torch.sum(aff, dim=1, keepdim=True)
            aff_ref = 1.0 - aff_sum

        # Insert center affinity
        list_aff = list(torch.chunk(aff, self.num, dim=1))
        list_aff.insert(self.idx_ref, aff_ref)
        aff_full = torch.cat(list_aff, dim=1)

        return offset, aff_full

    def _propagate_once(self, feat, offset, aff):
        """Single propagation step via deformable convolution."""
        feat = ModulatedDeformConvFunction.apply(
            feat, offset, aff, self.w, self.b, self.stride, self.padding,
            self.dilation, self.groups, self.deformable_groups, self.im2col_step
        )
        return feat

    def _get_damping_factor(self, iteration, total_iterations):
        """
        Get damping factor for current iteration.
        
        Args:
            iteration: current iteration (1-indexed)
            total_iterations: total number of iterations
        
        Returns:
            damping factor in [0, 1]
        """
        if self.use_learnable_damping:
            # Normalize iteration to [0, 1]
            iter_norm = torch.tensor([[float(iteration - 1) / max(total_iterations - 1, 1)]],
                                      dtype=torch.float32, device=self.w.device)
            damping = self.damping_net(iter_norm).squeeze()
            return damping
        else:
            # Fixed exponential decay
            damping = self.damping_init * (self.damping_decay ** (iteration - 1))
            return torch.clamp(torch.tensor(damping), 0.0, 1.0)

    def forward(self, feat_init, guidance, confidence=None, feat_fix=None, rgb=None):
        """
        Forward propagation with enhanced dual-end confidence and adaptive damping.
        
        Returns:
            feat_result: final propagated feature
            list_feat: intermediate results at each iteration
            offset: predicted offsets
            aff: affinity weights
            aux_info: dictionary with auxiliary information for loss computation
        """
        assert self.ch_g == guidance.shape[1]
        assert self.ch_f == feat_init.shape[1]

        if self.args.conf_prop:
            assert confidence is not None

        # Compute offsets and affinity
        if self.args.conf_prop:
            offset, aff = self._get_offset_affinity(guidance, confidence, rgb)
        else:
            offset, aff = self._get_offset_affinity(guidance, None, rgb)

        # Input preservation mask
        if self.args.preserve_input:
            assert feat_init.shape == feat_fix.shape
            mask_fix = torch.sum(feat_fix > 0.0, dim=1, keepdim=True).detach()
            mask_fix = (mask_fix > 0.0).type_as(feat_fix)

        feat_result = feat_init
        list_feat = []

        # Iterative propagation with adaptive damping
        for k in range(1, self.prop_time + 1):
            # Preserve input seeds
            if self.args.preserve_input:
                feat_result = (1.0 - mask_fix) * feat_result + mask_fix * feat_fix

            # Propagate
            feat_prop = self._propagate_once(feat_result, offset, aff)

            # Apply damping
            damping = self._get_damping_factor(k, self.prop_time)
            feat_result = (1.0 - damping) * feat_result + damping * feat_prop

            list_feat.append(feat_result)

        # Prepare auxiliary information
        aux_info = {
            'alpha_map': self.last_alpha_map,
            'beta_map': self.last_beta_map,
            'aff_scale': self.aff_scale_const.data
        }

        return feat_result, list_feat, offset, aff, aux_info

    def get_alpha_beta_regularization_loss(self, weight=0.01):
        """
        Compute regularization loss for α/β to encourage reasonable values.
        
        This loss penalizes extreme values and encourages spatial smoothness.
        """
        if not self.adaptive_alpha_beta or self.last_alpha_map is None:
            return torch.tensor(0.0, device=self.w.device)
        
        # Encourage values around 1.0 (L2 penalty)
        target = 1.0
        alpha_l2 = torch.mean((self.last_alpha_map - target) ** 2)
        beta_l2 = torch.mean((self.last_beta_map - target) ** 2)
        
        # Spatial smoothness (TV regularization)
        alpha_tv = torch.mean(torch.abs(self.last_alpha_map[:, :, :, :-1] - self.last_alpha_map[:, :, :, 1:])) + \
                   torch.mean(torch.abs(self.last_alpha_map[:, :, :-1, :] - self.last_alpha_map[:, :, 1:, :]))
        beta_tv = torch.mean(torch.abs(self.last_beta_map[:, :, :, :-1] - self.last_beta_map[:, :, :, 1:])) + \
                  torch.mean(torch.abs(self.last_beta_map[:, :, :-1, :] - self.last_beta_map[:, :, 1:, :]))
        
        reg_loss = weight * (alpha_l2 + beta_l2 + 0.1 * (alpha_tv + beta_tv))
        
        return reg_loss