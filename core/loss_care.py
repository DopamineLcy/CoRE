import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from core.loss import CoRELoss
from utils.dist_utils import all_gather_with_grad


class CARELoss(CoRELoss):
    """CA-NCE with Concept-Aware Regional Existence (CARE) supervision."""

    def __init__(
        self,
        spatial_loss_weight=0.2,
        spatial_positive_loss_weight=1.0,
        spatial_absence_loss_weight=1.0,
        spatial_pool_temperature=0.07,
        spatial_loss_warmup_iterations=2000,
        spatial_score_source="patch",
        spatial_patch_pool="smoothmax",
        spatial_negative_policy="explicit_absence",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.spatial_loss_weight = float(spatial_loss_weight)
        self.spatial_positive_loss_weight = float(spatial_positive_loss_weight)
        self.spatial_absence_loss_weight = float(spatial_absence_loss_weight)
        self.spatial_pool_temperature = float(spatial_pool_temperature)
        self.spatial_loss_warmup_iterations = int(spatial_loss_warmup_iterations)
        self.spatial_score_source = spatial_score_source
        self.spatial_patch_pool = spatial_patch_pool
        self.spatial_negative_policy = spatial_negative_policy

        if self.spatial_loss_weight < 0:
            raise ValueError("spatial_loss_weight must be non-negative")
        if self.spatial_positive_loss_weight < 0:
            raise ValueError("spatial_positive_loss_weight must be non-negative")
        if self.spatial_absence_loss_weight < 0:
            raise ValueError("spatial_absence_loss_weight must be non-negative")
        if self.spatial_pool_temperature <= 0:
            raise ValueError("spatial_pool_temperature must be positive")
        if self.spatial_loss_warmup_iterations < 0:
            raise ValueError("spatial_loss_warmup_iterations must be non-negative")
        if self.spatial_score_source not in {"patch", "image"}:
            raise ValueError("spatial_score_source must be 'patch' or 'image'")
        if self.spatial_patch_pool not in {"smoothmax", "mean"}:
            raise ValueError("spatial_patch_pool must be 'smoothmax' or 'mean'")
        if self.spatial_negative_policy not in {"explicit_absence", "core_absence"}:
            raise ValueError(
                "spatial_negative_policy must be 'explicit_absence' or 'core_absence'"
            )

        self.spatial_logit_scale = nn.Parameter(
            torch.tensor([math.log(10.0)], dtype=torch.float32)
        )
        self.spatial_logit_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def _pool_spatial_scores(self, raw_sim_scores):
        scores = raw_sim_scores.float()
        if self.spatial_patch_pool == "mean":
            return scores.mean(dim=-1)

        temperature = self.spatial_pool_temperature
        return temperature * (
            torch.logsumexp(scores / temperature, dim=-1)
            - math.log(scores.shape[-1])
        )

    def _compute_spatial_masks(
        self,
        image_presence_map,
        image_explicit_absence_map,
        text_entity_ids,
        text_is_pos,
        text_src_indices,
    ):
        """Construct Q in text-image layout using only reliable spatial labels."""
        device = image_presence_map.device
        batch_size = image_presence_map.shape[0]
        image_ids = torch.arange(batch_size, device=device)
        valid_text = text_entity_ids != -1
        safe_entity_ids = text_entity_ids.masked_fill(~valid_text, 0)

        image_status = image_presence_map.t()[safe_entity_ids]
        same_instance = text_src_indices.unsqueeze(1) == image_ids.unsqueeze(0)
        positive_text = text_is_pos.bool().unsqueeze(1)
        positive_mask = (
            positive_text
            & same_instance
            & (image_status == 1)
            & valid_text.unsqueeze(1)
        )

        if self.spatial_negative_policy == "explicit_absence":
            if image_explicit_absence_map is None:
                raise ValueError("CARE requires explicit_absence_values from the dataset")
            explicit_absence = image_explicit_absence_map.t()[safe_entity_ids].bool()
            negative_mask = positive_text & explicit_absence
        else:
            negative_mask = positive_text & (image_status == 0)

        negative_mask &= valid_text.unsqueeze(1) & ~positive_mask
        return positive_mask, negative_mask

    def _spatial_siglip_loss(self, spatial_scores, positive_mask, negative_mask):
        scores = spatial_scores.t().float()
        logits = scores * self.spatial_logit_scale.exp() + self.spatial_logit_bias
        positive_mask_f = positive_mask.float()
        negative_mask_f = negative_mask.float()
        positive_count = positive_mask_f.sum(dim=1)
        negative_count = negative_mask_f.sum(dim=1)
        eligible = (positive_count > 0) & (negative_count > 0)

        positive_loss = (
            F.softplus(-logits) * positive_mask_f
        ).sum(dim=1) / positive_count.clamp_min(1.0)
        negative_loss = (
            F.softplus(logits) * negative_mask_f
        ).sum(dim=1) / negative_count.clamp_min(1.0)

        if eligible.any():
            positive_score_per_text = (
                (scores * positive_mask_f).sum(dim=1)
                / positive_count.clamp_min(1.0)
            )
            negative_score_per_text = (
                (scores * negative_mask_f).sum(dim=1)
                / negative_count.clamp_min(1.0)
            )
            per_text_loss = (
                self.spatial_positive_loss_weight * positive_loss
                + self.spatial_absence_loss_weight * negative_loss
            )
            loss = per_text_loss[eligible].mean()
            positive_branch_loss = positive_loss[eligible].mean()
            absence_branch_loss = negative_loss[eligible].mean()
            positive_score = positive_score_per_text[eligible].mean()
            negative_score = negative_score_per_text[eligible].mean()
            margin = (positive_score_per_text - negative_score_per_text)[eligible].mean()
            eligible_fraction = eligible.float().mean()
        else:
            loss = logits.sum() * 0.0
            zero = scores.sum() * 0.0
            positive_branch_loss = zero
            absence_branch_loss = zero
            positive_score = zero
            negative_score = zero
            margin = zero
            eligible_fraction = zero

        return loss, {
            "loss_care_positive": positive_branch_loss.detach(),
            "loss_care_absence": absence_branch_loss.detach(),
            "spatial_pos_score": positive_score.detach(),
            "spatial_neg_score": negative_score.detach(),
            "spatial_margin": margin.detach(),
            "spatial_eligible_fraction": eligible_fraction.detach(),
        }

    def _effective_spatial_weight(self, global_step):
        if self.spatial_loss_weight == 0:
            return 0.0
        if global_step is None or self.spatial_loss_warmup_iterations == 0:
            return self.spatial_loss_weight
        progress = min(
            max(float(global_step), 0.0) / self.spatial_loss_warmup_iterations,
            1.0,
        )
        return self.spatial_loss_weight * progress

    def _compute_local_scores(self, text_features, vision_tokens, attention_temperature):
        """Return CA-NCE image scores and the selected CARE bag scores."""
        if self.spatial_score_source == "image":
            image_scores, _ = self.similarity_logit(
                text_features, vision_tokens, temperature=attention_temperature
            )
            return image_scores, image_scores

        queries = F.normalize(text_features, p=2, dim=-1)
        image_features = F.normalize(vision_tokens, p=2, dim=-1)
        raw_sim_scores = torch.einsum("nd,bld->bnl", queries, image_features)
        attention = F.softmax(raw_sim_scores / attention_temperature, dim=-1)
        aggregated = torch.einsum("bnl,bld->bnd", attention, image_features)
        image_scores = (
            F.normalize(aggregated, p=2, dim=-1) * queries.unsqueeze(0)
        ).sum(dim=-1)

        spatial_raw = (
            raw_sim_scores[:, :, 1:]
            if self.use_vision_cls_token
            else raw_sim_scores
        )
        return image_scores, self._pool_spatial_scores(spatial_raw)

    def forward(
        self,
        vision_tokens,
        text_features,
        image_presence_map,
        text_entity_ids,
        text_is_pos,
        text_src_indices=None,
        text_attributes=None,
        image_attributes=None,
        image_explicit_absence_map=None,
        global_step=None,
    ):
        device = vision_tokens.device
        if not self.use_vision_cls_token:
            vision_tokens = vision_tokens[:, 1:]
        if text_src_indices is None:
            texts_per_image = text_features.shape[0] // vision_tokens.shape[0]
            text_src_indices = torch.arange(
                vision_tokens.shape[0], device=device
            ).repeat_interleave(texts_per_image)

        if self.world_size > 1:
            global_text_features = all_gather_with_grad(text_features)

            def gather_tensor(local_tensor):
                gathered = [torch.zeros_like(local_tensor) for _ in range(self.world_size)]
                dist.all_gather(gathered, local_tensor)
                return torch.cat(gathered, dim=0)

            global_text_ids = gather_tensor(text_entity_ids)
            global_is_pos = gather_tensor(text_is_pos)
            raw_global_src_ids = gather_tensor(text_src_indices)
            local_text_count = text_src_indices.shape[0]
            local_batch_size = vision_tokens.shape[0]
            offsets = (
                torch.arange(self.world_size, device=device).repeat_interleave(local_text_count)
                * local_batch_size
            )
            global_src_indices = raw_global_src_ids + offsets
            global_presence_map = gather_tensor(image_presence_map)
            global_explicit_absence_map = gather_tensor(image_explicit_absence_map)

            gathered_text_attributes = [None] * self.world_size
            dist.all_gather_object(gathered_text_attributes, text_attributes)
            global_text_attributes = [
                item for rank_items in gathered_text_attributes for item in rank_items
            ]
            gathered_image_attributes = [None] * self.world_size
            dist.all_gather_object(gathered_image_attributes, image_attributes)
            global_image_attributes = [
                item for rank_items in gathered_image_attributes for item in rank_items
            ]
        else:
            global_text_features = text_features
            global_text_ids = text_entity_ids
            global_is_pos = text_is_pos
            global_src_indices = text_src_indices
            global_presence_map = image_presence_map
            global_explicit_absence_map = image_explicit_absence_map
            global_text_attributes = text_attributes
            global_image_attributes = image_attributes

        attention_temperature = (
            self.attn_temperature.exp()
            if self.attn_temperature is not None
            else self.loss_temperature.exp()
        )
        local_logits, local_spatial_scores = self._compute_local_scores(
            global_text_features, vision_tokens, attention_temperature
        )
        if self.world_size > 1:
            logits = all_gather_with_grad(local_logits)
            spatial_scores = all_gather_with_grad(local_spatial_scores)
        else:
            logits = local_logits
            spatial_scores = local_spatial_scores

        loss_ca_nce = self._loss(
            logits=logits,
            image_presence_map=global_presence_map,
            text_entity_ids=global_text_ids,
            text_is_pos=global_is_pos,
            text_src_indices=global_src_indices,
            text_attributes=global_text_attributes,
            image_attributes=global_image_attributes,
        )
        positive_mask, negative_mask = self._compute_spatial_masks(
            image_presence_map=global_presence_map,
            image_explicit_absence_map=global_explicit_absence_map,
            text_entity_ids=global_text_ids,
            text_is_pos=global_is_pos,
            text_src_indices=global_src_indices,
        )
        loss_care, spatial_metrics = self._spatial_siglip_loss(
            spatial_scores, positive_mask, negative_mask
        )
        effective_weight = self._effective_spatial_weight(global_step)
        loss = loss_ca_nce + effective_weight * loss_care

        return {
            "loss": loss,
            "loss_ca_nce": loss_ca_nce,
            "loss_care": loss_care,
            "spatial_loss_weight": torch.tensor(
                effective_weight, device=device, dtype=torch.float32
            ),
            "spatial_positive_loss_weight": torch.tensor(
                self.spatial_positive_loss_weight,
                device=device,
                dtype=torch.float32,
            ),
            "spatial_absence_loss_weight": torch.tensor(
                self.spatial_absence_loss_weight,
                device=device,
                dtype=torch.float32,
            ),
            "spatial_logit_scale": self.spatial_logit_scale.exp(),
            "spatial_logit_bias": self.spatial_logit_bias,
            "loss_temperature_exp": self.loss_temperature.exp(),
            "attn_temperature_exp": (
                self.attn_temperature.exp()
                if self.attn_temperature is not None
                else torch.tensor(0.0, device=device)
            ),
            "pos_avg_logits": logits.mean(),
            "neg_avg_logits": torch.tensor(0.0, device=device),
            **spatial_metrics,
        }
