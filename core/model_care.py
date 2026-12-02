import numpy as np
import torch
import torch.nn as nn

from core.loss_care import CARELoss
from core.model import TextEncoder, VisionEncoder


class CoREModel(nn.Module):
    """CoRE model with concept-guided relation and CARE supervision."""

    supports_global_step = True

    def __init__(self, args=None):
        super().__init__()
        self.args = args
        self.vision_encoder = VisionEncoder(args=args)
        self.text_encoder = TextEncoder(args=args)

        projection_dim = args.proj_dim
        self.vision_proj = nn.Linear(
            self.vision_encoder.feature_dim, projection_dim, bias=False
        )
        self.text_proj = nn.Linear(768, projection_dim, bias=False)
        self._init_weights(self.vision_proj)
        self._init_weights(self.text_proj)
        self.vision_encoder.transformer_blocks.apply(self._init_weights)

        self.criterion = CARELoss(
            hidden_dim=projection_dim,
            attn_temperature=args.attn_temperature,
            use_vision_cls_token=args.use_vision_cls_token,
            init_logit_scale=args.init_logit_scale,
            init_logit_bias=args.init_logit_bias,
            sim_op="cos",
            world_size=args.world_size,
            rank=args.rank,
            nli_model_path=args.nli_model_path,
            load_nli_model=getattr(args, "hard_negative_mining", True),
            global_suppression_mode=getattr(
                args, "global_suppression_mode", "core"
            ),
            spatial_loss_weight=args.spatial_loss_weight,
            spatial_positive_loss_weight=getattr(
                args, "spatial_positive_loss_weight", 1.0
            ),
            spatial_absence_loss_weight=getattr(
                args, "spatial_absence_loss_weight", 1.0
            ),
            spatial_pool_temperature=args.spatial_pool_temperature,
            spatial_loss_warmup_iterations=args.spatial_loss_warmup_iterations,
            spatial_score_source=args.spatial_score_source,
            spatial_patch_pool=args.spatial_patch_pool,
            spatial_negative_policy=args.spatial_negative_policy,
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, batch, device, debug=True, global_step=None):
        images = batch["images"].to(device, non_blocking=True)
        presence_values = batch["presence_values"].to(device, non_blocking=True)
        explicit_absence_values = batch["explicit_absence_values"].to(
            device, non_blocking=True
        )
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        text_is_pos = batch["text_is_pos"].to(device, non_blocking=True)
        text_entity_ids = batch["text_entity_ids"].to(device, non_blocking=True)
        text_src_indices = batch["text_src_indices"].to(device, non_blocking=True)
        text_attributes = batch.get("text_attributes")
        image_attributes = batch.get("image_attributes")
        if hasattr(text_attributes, "data"):
            text_attributes = text_attributes.data
        if hasattr(image_attributes, "data"):
            image_attributes = image_attributes.data

        text_count = input_ids.shape[0]
        text_features = self.text_encoder(
            input_ids=input_ids.view(text_count, 1, -1),
            attention_mask=attention_mask.view(text_count, 1, -1),
        )
        text_features = self.text_proj(text_features).view(-1, self.args.proj_dim)
        vision_tokens = self.vision_proj(self.vision_encoder(images))

        return self.criterion(
            vision_tokens=vision_tokens,
            text_features=text_features,
            image_presence_map=presence_values,
            text_entity_ids=text_entity_ids,
            text_is_pos=text_is_pos,
            text_src_indices=text_src_indices,
            text_attributes=text_attributes,
            image_attributes=image_attributes,
            image_explicit_absence_map=explicit_absence_values,
            global_step=global_step,
        )

    def compute_logits(self, pixel_values, encoded_key_phrases, **kwargs):
        image_tokens = self.vision_proj(self.vision_encoder(pixel_values))
        batch_encoding = (
            encoded_key_phrases[0]
            if isinstance(encoded_key_phrases, list)
            else encoded_key_phrases
        )
        input_ids = batch_encoding["input_ids"].to(pixel_values.device)
        attention_mask = batch_encoding["attention_mask"].to(pixel_values.device)
        if input_ids.dim() == 2:
            input_ids = input_ids.unsqueeze(0)
            attention_mask = attention_mask.unsqueeze(0)

        text_features = self.text_proj(
            self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        ).view(-1, self.args.proj_dim)
        compute_tokens = image_tokens
        if not self.criterion.use_vision_cls_token:
            compute_tokens = compute_tokens[:, 1:]
        temperature = (
            self.criterion.attn_temperature.exp()
            if self.criterion.attn_temperature is not None
            else self.criterion.loss_temperature.exp()
        )
        logits, similarity_scores = self.criterion.similarity_logit(
            text_features, compute_tokens, temperature=temperature
        )
        if self.criterion.use_vision_cls_token:
            similarity_scores = similarity_scores[:, :, 1:]
        return {
            "logits": logits / temperature,
            "similarity_scores": similarity_scores,
        }
