"""
Copyright (c) 2023, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Modified for Directional Reliability-aware TME:
1. Remove PTE/TOP from the active training objective.
2. Keep RFQ as the main retrieval branch.
3. Add vMF-style kappa modeling.
4. Add triplet reliability estimation.
5. Add text-guided token-level denoising.
6. Add uncertainty-aware weighted contrastive learning.
"""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F

from lavis.common.registry import registry
from lavis.models.blip2_models.blip2 import (
    Blip2Base,
    disabled_train,
)

from utility import (
    weighted_info_nce,
    reliability_bce_loss,
    kappa_calibration_loss,
    token_entropy_loss,
)


@registry.register_model("blip2_cir_image_diff_features")
class Blip2QformerCirImageDiffFeatures(Blip2Base):
    """
    Directional Reliability-aware BLIP2-QFormer model for CIR.

    Compared with the original TME implementation:
    - RFQ is retained as the main composed-query branch.
    - PTE branch is removed from the active objective.
    - TOP branch is removed from the active objective.
    - vMF-style concentration kappa is added to model query reliability.
    - Token-level text-guided denoising is added before query aggregation.
    - GMM clean probability is used as soft supervision, not only hard filtering.
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        cross_attention_freq=2,
        embed_dim=256,
        max_txt_len=32,
    ):
        super().__init__()

        self.tokenizer = self.init_tokenizer()

        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model,
            img_size,
            drop_path_rate,
            use_grad_checkpoint,
            vit_precision,
        )

        if freeze_vit:
            for _, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            self.visual_encoder = self.visual_encoder.eval()
            self.visual_encoder.train = disabled_train
            logging.info("freeze vision encoder")

        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token,
            self.visual_encoder.num_features,
            cross_attention_freq,
        )
        self.Qformer.resize_token_embeddings(len(self.tokenizer))

        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        hidden_size = self.Qformer.config.hidden_size

        self.vision_proj = nn.Linear(hidden_size, embed_dim)
        self.text_proj = nn.Linear(hidden_size, embed_dim)

        # Keep these two modules for checkpoint compatibility with original TME,
        # but they are no longer used in the active loss.
        self.d2t_proj = nn.Linear(self.visual_encoder.embed_dim, self.visual_encoder.embed_dim)
        self.prompt_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, hidden_size)
        )
        self.prompt_tokens.data.normal_(mean=0.0, std=self.Qformer.config.initializer_range)

        self.temp = nn.Parameter(0.07 * torch.ones([]))
        self.max_txt_len = max_txt_len
        self.num_query_token = num_query_token

        # --------------------------
        # Directional reliability heads
        # --------------------------
        self.kappa_q_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_size // 2),
            nn.Linear(hidden_size // 2, 1),
        )

        self.kappa_t_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_size // 2),
            nn.Linear(hidden_size // 2, 1),
        )

        # Token-level relevance and reliability.
        self.token_score_proj = nn.Linear(hidden_size, hidden_size)
        self.text_score_proj = nn.Linear(hidden_size, hidden_size)
        self.token_rel_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

        # Triplet-level reliability from directional statistics.
        # Features: pos_score, margin, delta_text_consistency, kappa_q_norm, kappa_t_norm
        self.reliability_head = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Linear(32, 1),
        )

        # Default hyper-parameters. They will be overwritten by precompute_train.py.
        self.kappa_min = 1.0
        self.kappa_max = 25.0
        self.topk_tokens = 8
        self.local_alpha = 0.5
        self.rel_gmm_lambda = 0.5
        self.kappa_score_scale = 0.20
        self.min_sample_weight = 0.05

    def set_reliability_config(
        self,
        kappa_min: float = 1.0,
        kappa_max: float = 25.0,
        topk_tokens: int = 8,
        local_alpha: float = 0.5,
        rel_gmm_lambda: float = 0.5,
        kappa_score_scale: float = 0.20,
        min_sample_weight: float = 0.05,
    ):
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)
        self.topk_tokens = int(topk_tokens)
        self.local_alpha = float(local_alpha)
        self.rel_gmm_lambda = float(rel_gmm_lambda)
        self.kappa_score_scale = float(kappa_score_scale)
        self.min_sample_weight = float(min_sample_weight)

    @torch.no_grad()
    def vit_encode(self, image):
        return self.visual_encoder(image)

    def _to_model_float(self, x):
        """
        Precomputed ViT features may be saved as float16 to reduce disk/RAM usage.
        Q-Former and projection heads are usually float32, so we cast features
        back to float32 before feeding them into Q-Former/Linear layers.
        """
        if x is None:
            return None
        return x.to(dtype=torch.float32)

    def _positive_kappa(self, raw_kappa: torch.Tensor) -> torch.Tensor:
        """
        Map raw scalar to [kappa_min, kappa_max].
        """
        kappa = torch.sigmoid(raw_kappa).squeeze(-1)
        kappa = self.kappa_min + (self.kappa_max - self.kappa_min) * kappa
        return kappa

    def _norm_kappa(self, kappa: torch.Tensor) -> torch.Tensor:
        return (kappa - self.kappa_min) / max(self.kappa_max - self.kappa_min, 1e-6)

    def encode_image(self, image_embeds, query_tokens=None, ln=True):
        """
        Encode precomputed ViT features with Q-Former query tokens.
        """
        image_embeds = self._to_model_float(image_embeds)

        if ln:
            image_embeds = self.ln_vision(image_embeds)

        if query_tokens is None:
            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        query_tokens = self._to_model_float(query_tokens)

        image_atts = torch.ones(
            image_embeds.size()[:-1],
            dtype=torch.long,
            device=image_embeds.device,
        )

        image_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )

        return image_output.last_hidden_state

    def _masked_text_mean(self, text_hidden: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        """
        text_hidden: [B, L, H]
        text_mask: [B, L]
        """
        text_mask = text_mask.float().unsqueeze(-1)
        denom = text_mask.sum(dim=1).clamp_min(1.0)
        return (text_hidden * text_mask).sum(dim=1) / denom

    def _token_level_denoise(
        self,
        hidden: torch.Tensor,
        text_tokens,
        no_image: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Build composed query with text-guided token-level denoising.

        hidden:
            Q-Former output. For normal fusion, query tokens are placed before text tokens.
        """
        if no_image:
            token_num = 0
            global_hidden = hidden[:, token_num, :]
            z_global = F.normalize(self.text_proj(global_hidden), dim=-1)
            aux = {
                "global_hidden": global_hidden,
                "token_weights": None,
                "token_rel": None,
                "token_score": None,
            }
            return z_global, aux

        q_len = self.num_query_token
        query_hidden = hidden[:, :q_len, :]
        text_hidden = hidden[:, q_len:, :]

        global_hidden = hidden[:, q_len, :]
        z_global = F.normalize(self.text_proj(global_hidden), dim=-1)

        text_summary = self._masked_text_mean(text_hidden, text_tokens.attention_mask)

        q_score = F.normalize(self.token_score_proj(query_hidden), dim=-1)
        t_score = F.normalize(self.text_score_proj(text_summary), dim=-1)

        token_score = torch.einsum("bnh,bh->bn", q_score, t_score)
        token_rel = torch.sigmoid(self.token_rel_head(query_hidden)).squeeze(-1)

        topk = min(max(int(self.topk_tokens), 1), query_hidden.shape[1])
        _, topk_idx = token_score.topk(k=topk, dim=1)

        topk_mask = torch.zeros_like(token_score, dtype=torch.bool)
        topk_mask.scatter_(1, topk_idx, True)

        token_logits = token_score + torch.log(token_rel.clamp_min(1e-6))
        token_logits = token_logits.masked_fill(~topk_mask, -1e4)

        token_weights = torch.softmax(token_logits, dim=1)

        token_mu = F.normalize(self.text_proj(query_hidden), dim=-1)
        z_local = torch.einsum("bn,bnd->bd", token_weights, token_mu)
        z_local = F.normalize(z_local, dim=-1)

        z_query = F.normalize(
            (1.0 - self.local_alpha) * z_global + self.local_alpha * z_local,
            dim=-1,
        )

        aux = {
            "global_hidden": global_hidden,
            "text_summary": text_summary,
            "token_weights": token_weights,
            "token_rel": token_rel,
            "token_score": token_score,
        }

        return z_query, aux

    def encode_fusion(
        self,
        F_image,
        text_tokens,
        no_image=False,
        diff_embeds=None,
        clean_label=None,
        pn_loss=None,
        return_aux=False,
    ):
        """
        Fuse image query tokens and modification text.

        Note:
        - diff_embeds / clean_label / pn_loss are retained only for compatibility.
        - The active model no longer uses the PTE image-diff branch.
        """
        bs = text_tokens.input_ids.shape[0]

        F_image = self._to_model_float(F_image)
        diff_embeds = self._to_model_float(diff_embeds)
        image_atts = torch.ones(
            F_image.shape[:-1],
            dtype=torch.long,
            device=F_image.device,
        )

        attention_mask = torch.cat([image_atts, text_tokens.attention_mask], dim=1)

        if diff_embeds is not None:
            diff_atts = torch.ones(
                diff_embeds.shape[:-1],
                dtype=torch.long,
                device=F_image.device,
            )
            attention_mask = torch.cat([image_atts, diff_atts], dim=1)

        assert F_image.shape[:-1] == (bs, self.num_query_token)

        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=F_image,
            attention_mask=attention_mask,
            return_dict=True,
            no_img=no_image,
            image_diff=diff_embeds,
            clean_label=clean_label,
            pn_loss=pn_loss,
        )

        if diff_embeds is not None:
            fusion_output, _ = fusion_output

        z_query, aux = self._token_level_denoise(
            hidden=fusion_output.last_hidden_state,
            text_tokens=text_tokens,
            no_image=no_image,
        )

        if return_aux:
            return z_query, aux
        return z_query

    def _score_matrix(
        self,
        z_query: torch.Tensor,
        z_target_tokens: torch.Tensor,
        kappa_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        z_query: [B, D]
        z_target_tokens: [B, N, D]
        return: [B, B]
        """
        sim_token = torch.einsum("qd,tnd->qtn", z_query, z_target_tokens)
        scores, _ = sim_token.max(dim=-1)

        if kappa_q is not None:
            kappa_norm = self._norm_kappa(kappa_q).clamp(0.0, 1.0)
            scale = 1.0 + self.kappa_score_scale * kappa_norm.unsqueeze(1)
            scores = scores * scale

        return scores

    def _estimate_triplet_reliability(
        self,
        scores: torch.Tensor,
        z_query: torch.Tensor,
        F_reference: torch.Tensor,
        F_target: torch.Tensor,
        kappa_q: torch.Tensor,
        kappa_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Estimate soft reliability of each positive triplet.
        """
        bs = scores.shape[0]
        device = scores.device

        pos_score = scores.diag()

        eye_mask = torch.eye(bs, dtype=torch.bool, device=device)
        neg_score = scores.masked_fill(eye_mask, -1e4).max(dim=1).values
        margin = pos_score - neg_score

        # Visual delta direction, only used during training for reliability estimation.
        delta_hidden = F_target.mean(dim=1) - F_reference.mean(dim=1)
        delta_mu = F.normalize(self.text_proj(delta_hidden), dim=-1)
        delta_text_consistency = F.cosine_similarity(delta_mu, z_query, dim=-1)

        kappa_q_norm = self._norm_kappa(kappa_q).clamp(0.0, 1.0)
        kappa_t_norm = self._norm_kappa(kappa_t).clamp(0.0, 1.0)

        rel_feat = torch.stack(
            [
                pos_score.detach(),
                margin.detach(),
                delta_text_consistency.detach(),
                kappa_q_norm.detach(),
                kappa_t_norm.detach(),
            ],
            dim=-1,
        )

        rel_logit = self.reliability_head(rel_feat).squeeze(-1)
        rel = torch.sigmoid(rel_logit)

        aux = {
            "pos_score": pos_score,
            "neg_score": neg_score,
            "margin": margin,
            "delta_text_consistency": delta_text_consistency,
            "rel_logit": rel_logit,
        }

        return rel, aux

        return rel, aux

    @torch.no_grad()
    def per_loss(self, reference_embeds, target_embeds, captions):
        """
        Used by the partitioner to estimate per-sample loss and similarity.
        """
        reference_embeds = self._to_model_float(reference_embeds)
        target_embeds = self._to_model_float(target_embeds)
        
        F_r = self.encode_image(reference_embeds)
        F_t = self.encode_image(target_embeds)

        sim_i2t = self.inference(F_r, F_t, captions)
        logits = sim_i2t / self.temp.clamp_min(1e-2)

        loss = -logits.log_softmax(dim=1).diag()
        return loss, sim_i2t.diag()

    def forward(self, samples, labels, pn_loss, warmup=None, extra: Optional[Dict] = None):
        """
        Active losses:
        - lrm: main uncertainty-aware composed retrieval loss.
        - lrel: triplet reliability supervision loss.
        - lkappa: kappa calibration loss.
        - ltoken: token denoising sparsity loss.

        Removed from active objective:
        - lsa / lrd from PTE.
        - lpm from TOP.
        """
        if extra is None:
            extra = {}

        image_embeds = self._to_model_float(samples["image"])
        target_embeds = self._to_model_float(samples["target"])
        text = samples["text_input"]

        labels = labels.float().to(image_embeds.device)
        clean_prob = extra.get("clean_prob", labels)
        clean_prob = clean_prob.float().to(image_embeds.device)

        # During warmup, trust all samples to avoid unstable early partitioning.
        if warmup is not None:
            labels = torch.ones_like(labels)
            clean_prob = torch.ones_like(clean_prob)

        image_embeds = self.ln_vision(image_embeds)

        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image_embeds.device)

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        F_reference = self.encode_image(image_embeds, query_tokens, ln=False)

        target_embeds = self.ln_vision(target_embeds)
        F_target = self.encode_image(target_embeds, query_tokens, ln=False)

        z_target = F.normalize(self.vision_proj(F_target), dim=-1)

        z_query, fusion_aux = self.encode_fusion(
            F_reference,
            text_tokens,
            return_aux=True,
        )

        kappa_q = self._positive_kappa(self.kappa_q_head(fusion_aux["global_hidden"]))
        kappa_t = self._positive_kappa(self.kappa_t_head(F_target.mean(dim=1)))

        scores = self._score_matrix(z_query, z_target, kappa_q=kappa_q)

        rel_triplet, rel_aux = self._estimate_triplet_reliability(
            scores=scores,
            z_query=z_query,
            F_reference=F_reference,
            F_target=F_target,
            kappa_q=kappa_q,
            kappa_t=kappa_t,
        )

        final_weight = (
            self.rel_gmm_lambda * clean_prob
            + (1.0 - self.rel_gmm_lambda) * rel_triplet.detach()
        )
        final_weight = final_weight.clamp(min=self.min_sample_weight, max=1.0)

        loss_dict = {}

        loss_dict["lrm"] = weighted_info_nce(
            scores=scores,
            sample_weight=final_weight,
            temperature=self.temp,
        )

        loss_dict["lrel"] = reliability_bce_loss(
            pred_logit=rel_aux["rel_logit"],
            target_rel=clean_prob.detach(),
        )

        loss_dict["lkappa"] = kappa_calibration_loss(
            kappa=kappa_q,
            clean_prob=clean_prob.detach(),
            margin=rel_aux["margin"].detach(),
            kappa_min=self.kappa_min,
            kappa_max=self.kappa_max,
        )

        if fusion_aux["token_weights"] is not None:
            loss_dict["ltoken"] = token_entropy_loss(fusion_aux["token_weights"])
        else:
            loss_dict["ltoken"] = torch.zeros([], device=image_embeds.device)

        # Logging-only tensors. precompute_train.py will not use them for backward.
        with torch.no_grad():
            loss_dict["k_q_mean"] = kappa_q.mean()
            loss_dict["k_q_std"] = kappa_q.std(unbiased=False)
            loss_dict["rel_mean"] = rel_triplet.mean()
            loss_dict["clean_prob_mean"] = clean_prob.mean()
            loss_dict["margin_mean"] = rel_aux["margin"].mean()
            loss_dict["delta_consistency_mean"] = rel_aux["delta_text_consistency"].mean()

            if fusion_aux["token_rel"] is not None:
                loss_dict["token_rel_mean"] = fusion_aux["token_rel"].mean()
            else:
                loss_dict["token_rel_mean"] = torch.zeros([], device=image_embeds.device)

        return loss_dict

    @torch.no_grad()
    def inference(self, F_reference, F_target, text):
        """
        Inference keeps the same return shape as original TME:
        [num_queries, num_gallery]
        """
        F_reference = self._to_model_float(F_reference)
        F_target = self._to_model_float(F_target)
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(F_reference.device)

        z_query, fusion_aux = self.encode_fusion(
            F_reference,
            text_tokens,
            return_aux=True,
        )

        z_target = F.normalize(self.vision_proj(F_target), dim=-1)
        kappa_q = self._positive_kappa(self.kappa_q_head(fusion_aux["global_hidden"]))

        sim_i2t = self._score_matrix(
            z_query=z_query,
            z_target_tokens=z_target,
            kappa_q=kappa_q,
        )

        return sim_i2t

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        cross_attention_freq = cfg.get("cross_attention_freq", 2)
        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)
        max_txt_len = cfg.get("max_txt_len", 32)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
        )

        model.load_checkpoint_from_config(cfg)
        return model