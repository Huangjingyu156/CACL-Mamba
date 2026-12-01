"""Bimodal residual Mamba model and adaptive attention fusion blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from speechbrain.nnet.normalization import LayerNorm


from mamba_ssm import Mamba
from .base import BaseNet


class ResidualMambaLayer(nn.Module):
    """
    This class implements a Residual Mamba Layer.
    """

    def __init__(self, d_model, dropout=0.0, mamba_config=None):
        super().__init__()
        assert mamba_config != None

        self.mamba = Mamba(d_model=d_model, **mamba_config)

        self.norm1 = LayerNorm(d_model, eps=1e-6)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, inference_params=None):
        out = x + self.norm1(self.mamba(x, inference_params))
        return out


class ResMambaBlock(nn.Module):
    """
    This class implements the Residual Mamba Block.

    The configured model uses one residual Mamba layer per block.
    """

    def __init__(self, output_sizes=[256], dropout=0.0, mamba_config=None):
        super().__init__()

        mamba_list = []
        for i in range(len(output_sizes)):
            mamba_list.append(
                ResidualMambaLayer(
                    d_model=output_sizes[i],
                    dropout=dropout,
                    mamba_config=mamba_config,
                )
            )

        self.mamba_layers = torch.nn.ModuleList(mamba_list)

    def forward(
        self,
        x,
        inference_params=None,
    ):
        out = x
        for mamba_layer in self.mamba_layers:
            out = mamba_layer(
                out,
                inference_params=inference_params,
            )

        return out


class UnimodalExtractionModule(nn.Module):
    """
    This class implements the Unimodal Feature Extraction Module.
    This module contains two Unimodal Feature Extraction (UFE) blocks, for audio and visual modalities, respectively.
    """

    def __init__(self, mm_output_sizes, dropout, mamba_config):
        super().__init__()
        self.UFE_a = ResMambaBlock(
            mm_output_sizes, dropout=dropout, mamba_config=mamba_config
        )

        self.UFE_v = ResMambaBlock(
            mm_output_sizes, dropout=dropout, mamba_config=mamba_config
        )

    def forward(self, xa, xv):
        xa = self.UFE_a(xa)
        xv = self.UFE_v(xv)
        return xa, xv


class ModalWiseAttention(nn.Module):
    """
    This class implements the Modal-wise Attention Block.
    """

    def __init__(self, mm_input_size):
        super().__init__()
        self.proj = nn.Linear(3, 3)
        self.conv1 = nn.Conv1d(
            mm_input_size * 3, mm_input_size * 2, 1, padding=0, dilation=1, bias=False
        )
        self.conv2 = nn.Conv1d(
            mm_input_size * 2, mm_input_size, 1, padding=0, dilation=1, bias=False
        )

    def forward(self, xa, xv, xi):
        avg1 = torch.mean(xa, dim=2, keepdim=True)
        avg2 = torch.mean(xv, dim=2, keepdim=True)
        avg3 = torch.mean(xi, dim=2, keepdim=True)

        attn_input = torch.cat([avg1, avg2, avg3], dim=2)
        attn_logits = self.proj(attn_input)
        attn_weights = F.softmax(attn_logits, dim=-1)

        aw1 = attn_weights[:, :, 0:1]
        aw2 = attn_weights[:, :, 1:2]
        aw3 = attn_weights[:, :, 2:3]

        x = torch.cat([aw1 * xa, aw2 * xv, aw3 * xi], dim=-1)
        x = self.conv1(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.conv2(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class AdaptiveAttentionMambaFusion(nn.Module):
    """
    This class implements the Adaptive Attention Mamba Fusion Module (AAMFM).
    It combines modality-wise attention with a multimodal Mamba encoder.
    """

    def __init__(
        self, mm_input_size=256, mm_output_sizes=[256], dropout=0.1, mamba_config=None
    ):
        super().__init__()

        self.MME = ResMambaBlock(
            mm_output_sizes, dropout=dropout, mamba_config=mamba_config
        )

        self.modal_attn = ModalWiseAttention(mm_input_size)

    def forward(self, xa, xv, xi):
        x = self.modal_attn(xa, xv, xi)
        x = self.MME(x)
        return x


class CACLMamba(BaseNet):
    """
    Bimodal model used by the CACL-Mamba LMVD training path.

    Args:
        audio_input_size (int): The LMVD experiment config supplies 128 audio features.
        video_input_size (int): The input size of visual features, which is 465 for the supported LMVD training path.
        mm_input_size (int): The input size of the multimodal features. Default is 256.
        mm_output_sizes (list): The output sizes of the multimodal features. Default is [256].
                                By default, only one ResMamba layer is used in each ResMamba block.
        dropout (float): The dropout rate. Default is 0.1.
        mamba_config (dict): The configuration of the Mamba layers.

    Returns:
        x (torch.Tensor): After self.classifier the predicted output of the model is obtained, which is transformed to binary depression labels in the main.py file.
    """

    def __init__(
        self,
        audio_input_size=25,
        video_input_size=136,
        mm_input_size=256,
        mm_output_sizes=[256],
        dropout=0.1,
        mamba_config=None,
    ):
        super().__init__()


        self.conv_audio = nn.Conv1d(
            audio_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False
        )
        self.conv_video = nn.Conv1d(
            video_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False
        )

        self.UFM = UnimodalExtractionModule(
            mm_output_sizes, dropout=dropout, mamba_config=mamba_config
        )

        self.CIME = nn.ModuleList()
        self.num_CIME = 1
        for _ in range(self.num_CIME):
            self.CIME.append(
                ResMambaBlock(
                    mm_output_sizes, dropout=dropout, mamba_config=mamba_config
                )
            )

        self.attenvector = AdaptiveAttentionMambaFusion(
            mm_input_size, mm_output_sizes, dropout, mamba_config=mamba_config
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.drop = nn.Dropout(0.6)
        self.output = nn.Linear(mm_output_sizes[-1], 1)

        nn.init.xavier_uniform_(self.conv_audio.weight.data)
        nn.init.xavier_uniform_(self.conv_video.weight.data)

    def feature_extractor(self, x, padding_mask=None):


        xa = x[:, :, 465:]
        xv = x[:, :, :465]


        xa = self.conv_audio(xa.permute(0, 2, 1)).permute(0, 2, 1)
        xv = self.conv_video(xv.permute(0, 2, 1)).permute(0, 2, 1)


        xi = torch.zeros_like(xa)

        xa, xv = self.UFM(xa, xv)

        for i in range(self.num_CIME):


            xi = self.CIME[i](xi + xa + xv) + (xa + xv)


        x_seq = self.attenvector(xa, xv, xi)


        if padding_mask is not None:

            mask_expanded = padding_mask.unsqueeze(-1).float()
            x_pooled = (x_seq * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1, keepdim=False)

            xa_pooled = (xa * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1, keepdim=False)
            xv_pooled = (xv * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1, keepdim=False)

        else:

            x_pooled = self.pool(x_seq.permute(0, 2, 1)).squeeze(-1)

            xa_pooled = self.pool(xa.permute(0, 2, 1)).squeeze(-1)
            xv_pooled = self.pool(xv.permute(0, 2, 1)).squeeze(-1)


        x_pooled = self.drop(x_pooled)


        return x_pooled, x_seq, xa_pooled, xv_pooled


    def classifier(self, x):

        if isinstance(x, tuple):
            x_pooled, _, xa_pooled, xv_pooled = x
        else:
            x_pooled = x
            xa_pooled, xv_pooled = None, None


        return self.output(x_pooled), x_pooled, xa_pooled, xv_pooled
