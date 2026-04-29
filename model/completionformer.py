"""
    CompletionFormer with Multi-Scale Supervision and NLSPNPlus
    ======================================================================
    Corrected version: Added back pred_init + dep (residual learning)
"""
from .nlspn_module import NLSPNPlus
from .backbone import Backbone
import torch
import torch.nn as nn


class CompletionFormer(nn.Module):
    def __init__(self, args):
        super(CompletionFormer, self).__init__()
        
        self.args = args
        self.prop_time = self.args.prop_time
        self.num_neighbors = self.args.prop_kernel * self.args.prop_kernel - 1
        
        # Backbone
        self.backbone = Backbone(args, mode='rgbd')
        
        # ===== NLSPNPlus Integration =====
        if self.prop_time > 0:
            if getattr(args, 'use_nlspn_plus', True):
                print("CompletionFormer: Using NLSPNPlus with adaptive confidence")
            else:
                print("CompletionFormer: Using original NLSPN")
                
            self.prop_layer = NLSPNPlus(
                args, 
                ch_g=self.num_neighbors,
                ch_f=1,
                k_g=3,
                k_f=self.args.prop_kernel
            )
        
        # 用于存储正则化损失
        self.reg_loss = 0.0
    
    def forward(self, sample, return_aux=False):
        """
        Args:
            sample: dict with keys
                - 'rgb': [B, 3, H, W]
                - 'dep': [B, 1, H, W] (sparse depth input)
                - 'gt': [B, 1, H, W] (ground truth for training)
            return_aux: bool, whether to return auxiliary predictions
        
        Returns:
            output: dict with keys
                - 'pred': [B, 1, H, W] final prediction
                - 'pred_init': [B, 1, H, W] initial prediction
                - 'pred_inter': list of intermediate predictions
                - 'guidance': [B, ch_g, H, W] guidance features
                - 'offset': offset maps
                - 'aff': affinity maps
                - 'gamma': affinity scaling
                - 'confidence': confidence maps
                - 'aux_depths': (optional) multi-scale predictions for supervision
        """
        rgb = sample['rgb']
        dep = sample['dep']
        
        # ===== 1. Backbone Forward - 根据return_aux决定是否获取辅助预测 =====
        if return_aux:
            # 训练时：获取辅助预测用于多尺度监督
            pred_init, guide, confidence, aux_depths = self.backbone(
                rgb, dep, return_aux=True
            )
        else:
            # 验证/测试时：不需要辅助预测
            pred_init, guide, confidence = self.backbone(
                rgb, dep, return_aux=False
            )
            aux_depths = None
        

        pred_init = pred_init + dep
        
        y_inter = [pred_init, ]
        conf_inter = [confidence, ]
        
        if self.prop_time > 0:
            # NLSPNPlus forward
            y, y_list, offset, aff, aux_info = self.prop_layer(
                feat_init=pred_init,
                guidance=guide,
                confidence=confidence,
                feat_fix=dep if self.args.preserve_input else None,  # 保留原始稀疏输入点
                rgb=rgb
            )
            
            # Extract affinity scale from aux_info
            if isinstance(aux_info, dict):
                aff_const = aux_info.get('aff_scale', torch.tensor(0.0).to(y.device))
            else:
                aff_const = aux_info
            
            # Compute regularization loss (only during training)
            if self.training and getattr(self.args, 'use_nlspn_plus', True) and \
               getattr(self.args, 'adaptive_alpha_beta', True):
                self.reg_loss = self.prop_layer.get_alpha_beta_regularization_loss(
                    weight=self.args.alpha_beta_reg_weight
                )
                
                # Optional: save alpha/beta for visualization
                if hasattr(self.prop_layer, 'last_alpha_map'):
                    self.last_alpha_map = self.prop_layer.last_alpha_map
                    self.last_beta_map = self.prop_layer.last_beta_map
            else:
                self.reg_loss = 0.0
            
            # Add intermediate results
            y_inter.extend(y_list)
        
        else:
            # No propagation
            y = pred_init
            offset = torch.zeros_like(y)
            aff = torch.zeros_like(y)
            aff_const = torch.zeros_like(y).mean()
            self.reg_loss = 0.0
        
        # ===== 3. Post-processing =====
        # Remove negative depth
        y = torch.clamp(y, min=0)
        
        # Best at first (reverse intermediate results)
        y_inter.reverse()
        conf_inter.reverse()
        
        if not self.args.conf_prop:
            conf_inter = None
        
        # ===== 4. Prepare Output =====
        output = {
            'pred': y, 
            'pred_init': pred_init, 
            'pred_inter': y_inter,
            'guidance': guide, 
            'offset': offset, 
            'aff': aff,
            'gamma': aff_const, 
            'confidence': conf_inter
        }
        
        # Add auxiliary predictions for multi-scale supervision
        if return_aux and aux_depths is not None:
            output['aux_depths'] = aux_depths
        
        return output
    
    def get_regularization_loss(self):
        """
        获取正则化损失，供main.py训练循环调用
        
        Returns:
            reg_loss: torch.Tensor or 0.0
        """
        return self.reg_loss
