import json
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.models.roi_heads import StandardRoIHead, ConvFCBBoxHead
from mmdet.models.builder import HEADS, build_roi_extractor
from mmdet.core import bbox2roi, bbox2result, bbox_overlaps
from mmcv.runner import force_fp32
from mmdet.core import multiclass_nms
from PIL import Image
from torchvision.ops import roi_align
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from pathlib import Path


class DINOv2RoITeacher(nn.Module):
    """Frozen DINOv2 teacher used for proposal-level relation distillation."""

    def __init__(self, dinov2_repo, model_name='dinov2_vits14', input_size=448, num_layers=4, roi_output_size=2,
                 roi_feature_mode='mean'):
        super().__init__()
        self.model_name = str(model_name)
        self.input_size = int(input_size)
        self.num_layers = int(num_layers)
        self.roi_output_size = int(roi_output_size)
        self.roi_feature_mode = str(roi_feature_mode)
        self.dinov2_repo = str(Path(dinov2_repo).expanduser().resolve())
        if not Path(self.dinov2_repo, 'hubconf.py').is_file():
            raise FileNotFoundError(
                'Invalid local DINOv2 repository: {}. hubconf.py was not found.'.format(self.dinov2_repo))
        self.backbone = torch.hub.load(repo_or_dir=self.dinov2_repo, model=self.model_name, source='local',
                                       pretrained=True)
        self.register_buffer('image_mean', torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(False)
        self.backbone.eval()
        return self

    def _preprocess(self, image):
        resized = TF.resize(image.convert('RGB'), [self.input_size, self.input_size],
                            interpolation=InterpolationMode.BICUBIC, antialias=True)
        x = TF.to_tensor(resized).unsqueeze(0).to(self.image_mean.device)
        return (x - self.image_mean) / self.image_std

    @torch.no_grad()
    def _feature_map(self, image):
        layers = self.backbone.get_intermediate_layers(self._preprocess(image), n=self.num_layers, reshape=True,
                                                       return_class_token=False, norm=True)
        if not isinstance(layers, (list, tuple)) or len(layers) == 0:
            raise RuntimeError('DINOv2 returned no intermediate feature maps.')
        return torch.stack([feature.float() for feature in layers], dim=0).mean(dim=0)

    @torch.no_grad()
    def forward(self, image, boxes):
        if boxes.numel() == 0:
            return boxes.new_empty((0, 0), dtype=torch.float32)
        feature_map = self._feature_map(image)
        _, _, feat_h, feat_w = feature_map.shape
        orig_w, orig_h = image.size
        scaled_boxes = boxes.to(feature_map.device, dtype=torch.float32).clone()
        scaled_boxes[:, [0, 2]] *= feat_w / float(orig_w)
        scaled_boxes[:, [1, 3]] *= feat_h / float(orig_h)
        pooled = roi_align(feature_map, [scaled_boxes], output_size=(self.roi_output_size, self.roi_output_size),
                           spatial_scale=1.0, sampling_ratio=2, aligned=True)
        if self.roi_feature_mode == 'mean':
            pooled = pooled.mean(dim=(-1, -2))
        elif self.roi_feature_mode == 'mean_max':
            pooled = torch.cat([pooled.mean(dim=(-1, -2)), pooled.amax(dim=(-1, -2))], dim=-1)
        elif self.roi_feature_mode == 'flatten':
            pooled = pooled.flatten(1)
        else:
            raise ValueError('Unsupported roi_feature_mode: {}'.format(self.roi_feature_mode))
        return F.normalize(pooled, dim=-1)


@HEADS.register_module()
class FViTBBoxHead(ConvFCBBoxHead):
    def __init__(self,
                 fixed_temperature=0,
                 learned_temperature=50.0,
                 class_embed=None,
                 seen_classes=None,
                 all_classes=None,
                 generic_object_embed=None,
                 vlm_temperature=100.0,
                 alpha=0.2,
                 beta=0.45,
                 learn_bg=False,
                 **kwargs):
        super(FViTBBoxHead, self).__init__(**kwargs)
        if fixed_temperature != 0:
            self.detect_temperature = fixed_temperature
        else:
            self.detect_temperature = torch.nn.Parameter(
                torch.tensor(learned_temperature))
        self.vlm_temperature = vlm_temperature
        self.alpha = alpha
        self.beta = beta
        self.learn_bg = learn_bg

        assert class_embed is not None, 'class embed is None'
        self.seen_classes = json.load(open(seen_classes)) + ['background']
        self.all_classes = json.load(open(all_classes)) + ['background']
        idx = [self.all_classes.index(seen) for seen in self.seen_classes]

        self.base_idx = torch.zeros(len(self.all_classes), dtype=bool)
        self.base_idx[idx] = True
        self.novel_idx = self.base_idx == False
        self.background_class_index = len(self.all_classes) - 1

        class_embed = torch.load(class_embed)
        all_embed = [class_embed[name] for name in self.all_classes]
        all_embed = torch.stack(all_embed, dim=0).permute(1, 0).contiguous()
        all_embed = F.normalize(all_embed, p=2, dim=0)

        self.register_buffer('all_embeddings', all_embed)
        if generic_object_embed is not None:
            generic_embed = torch.load(generic_object_embed)
            if isinstance(generic_embed, dict):
                generic_embed = torch.stack(list(generic_embed.values()), dim=0)
            if generic_embed.dim() != 2:
                raise ValueError('generic_object_embed should be a 2D tensor '
                                 'or a dict of 1D tensors')
            if generic_embed.size(0) == all_embed.size(0):
                generic_embed = generic_embed.contiguous()
            elif generic_embed.size(1) == all_embed.size(0):
                generic_embed = generic_embed.permute(1, 0).contiguous()
            else:
                raise ValueError('generic_object_embed dimension does not '
                                 'match class_embed dimension')
            generic_embed = F.normalize(generic_embed, p=2, dim=0)
            self.register_buffer('generic_object_embeddings', generic_embed)
        else:
            self.generic_object_embeddings = None
        if learn_bg:
            self.bg_embedding = nn.Parameter(all_embed[:, -1:])

    @property
    def all_embed(self):
        if self.learn_bg:
            bg_embed = F.normalize(self.bg_embedding, dim=0)
            return torch.cat([self.all_embeddings[:, :-1], bg_embed], dim=1)
        else:
            return self.all_embeddings

    def forward(self, x, vlm_box_feats=None):
        all_embed = self.all_embed.type_as(x)

        if vlm_box_feats is not None:
            normalized_vlm_box_feats = F.normalize(vlm_box_feats, dim=-1, p=2)
        else:
            normalized_vlm_box_feats = None

        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))

        # separate branches
        x_cls = x
        x_reg = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))  # FIXME: should discard the last relu

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        normalized_x_cls = x_cls / x_cls.norm(dim=-1, keepdim=True)
        cls_score = normalized_x_cls @ all_embed * self.detect_temperature

        if not self.training and normalized_vlm_box_feats is not None:
            cls_score = cls_score.softmax(dim=-1)
            vlm_score = normalized_vlm_box_feats @ all_embed * self.vlm_temperature
            vlm_score = vlm_score.softmax(dim=-1)

            cls_score[:, self.base_idx] = cls_score[:, self.base_idx] ** (
                    1 - self.alpha) * vlm_score[:, self.base_idx] ** self.alpha
            cls_score[:, self.novel_idx] = cls_score[:, self.novel_idx] ** (
                    1 - self.beta) * vlm_score[:, self.novel_idx] ** self.beta

        return cls_score, bbox_pred

    @force_fp32(apply_to=('cls_score', 'bbox_pred'))
    def get_bboxes(self,
                   rois,
                   cls_score,
                   bbox_pred,
                   img_shape,
                   scale_factor,
                   rescale=False,
                   cfg=None):
        # some loss (Seesaw loss..) may have custom activation
        if self.custom_cls_channels:
            scores = self.loss_cls.get_activation(cls_score)
        else:
            if self.training:
                scores = F.softmax(cls_score,
                                   dim=-1) if cls_score is not None else None
            else:
                scores = cls_score
        # bbox_pred would be None in some detector when with_reg is False,
        # e.g. Grid R-CNN.
        if bbox_pred is not None:
            bboxes = self.bbox_coder.decode(rois[..., 1:],
                                            bbox_pred,
                                            max_shape=img_shape)
        else:
            bboxes = rois[:, 1:].clone()
            if img_shape is not None:
                bboxes[:, [0, 2]].clamp_(min=0, max=img_shape[1])
                bboxes[:, [1, 3]].clamp_(min=0, max=img_shape[0])

        if rescale and bboxes.size(0) > 0:
            scale_factor = bboxes.new_tensor(scale_factor)
            bboxes = (bboxes.view(bboxes.size(0), -1, 4) / scale_factor).view(
                bboxes.size()[0], -1)

        if cfg is None:
            return bboxes, scores
        else:
            det_bboxes, det_labels = multiclass_nms(bboxes, scores,
                                                    cfg.score_thr, cfg.nms,
                                                    cfg.max_per_img)
            return det_bboxes, det_labels


@HEADS.register_module()
class FViTRoIHead(StandardRoIHead):
    def __init__(self,
                 vlm_roi_extractor=None,
                 box_refine_with_vlm=False,
                 box_refine_topk=0.3,
                 box_refine_blend=0.5,
                 box_refine_min_area_ratio=0.2,
                 box_refine_padding=0.0,
                 box_refine_resolution=14,
                 relation_distill=False,
                 relation_dinov2_repo='/home/l/.cache/torch/hub/facebookresearch_dinov2_main',
                 relation_model_name='dinov2_vitb14',
                 relation_input_size=448,
                 relation_num_layers=4,
                 relation_roi_output_size=2,
                 relation_roi_feature_mode='mean',
                 relation_rpn_pre_topk=64,
                 relation_max_rois_per_image=32,
                 relation_min_side=16.0,
                 relation_max_gt_iou=0.1,
                 relation_loss_weight=1.0,
                 relation_loss_type='smooth_l1',
                 relation_exclude_diagonal=True,
                 relation_fg_bg_margin=0.0,
                 relation_fg_score_thr=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.vlm_roi_extractor = build_roi_extractor(vlm_roi_extractor)
        self.box_refine_with_vlm = box_refine_with_vlm
        self.box_refine_topk = box_refine_topk
        self.box_refine_blend = box_refine_blend
        self.box_refine_min_area_ratio = box_refine_min_area_ratio
        self.box_refine_padding = box_refine_padding
        self.box_refine_resolution = box_refine_resolution
        self.relation_distill = bool(relation_distill)
        self.relation_rpn_pre_topk = int(relation_rpn_pre_topk)
        self.relation_max_rois_per_image = int(relation_max_rois_per_image)
        self.relation_min_side = float(relation_min_side)
        self.relation_max_gt_iou = float(relation_max_gt_iou)
        self.relation_loss_weight = float(relation_loss_weight)
        self.relation_loss_type = str(relation_loss_type)
        self.relation_exclude_diagonal = bool(relation_exclude_diagonal)
        self.relation_fg_bg_margin = float(relation_fg_bg_margin)
        self.relation_fg_score_thr = relation_fg_score_thr

        self.relation_teacher = None
        if self.relation_distill:
            self.relation_teacher = DINOv2RoITeacher(dinov2_repo=relation_dinov2_repo, model_name=relation_model_name,
                                                     input_size=relation_input_size, num_layers=relation_num_layers,
                                                     roi_output_size=relation_roi_output_size,
                                                     roi_feature_mode=relation_roi_feature_mode)

    def simple_test(self,
                    x,
                    proposal_list,
                    img_metas,
                    vlm_feat=None,
                    proposals=None,
                    rescale=False):
        assert self.with_bbox, 'Bbox head must be implemented.'

        det_bboxes, det_labels = self.simple_test_bboxes(
            x, img_metas, proposal_list, self.test_cfg, rescale=rescale, vlm_feat=vlm_feat)

        bbox_results = [
            bbox2result(det_bboxes[i], det_labels[i],
                        self.bbox_head.num_classes)
            for i in range(len(det_bboxes))
        ]

        if not self.with_mask:
            return bbox_results
        else:
            segm_results = self.simple_test_mask(
                x, img_metas, det_bboxes, det_labels, vlm_feat=vlm_feat, rescale=rescale)
            return list(zip(bbox_results, segm_results))

    def simple_test_mask(self,
                         x,
                         img_metas,
                         det_bboxes,
                         det_labels,
                         vlm_feat=None,
                         rescale=False):
        """Simple test for mask head without augmentation."""
        # image shapes of images in the batch
        ori_shapes = tuple(meta['ori_shape'] for meta in img_metas)
        scale_factors = tuple(meta['scale_factor'] for meta in img_metas)

        if isinstance(scale_factors[0], float):
            warnings.warn(
                'Scale factor in img_metas should be a '
                'ndarray with shape (4,) '
                'arrange as (factor_w, factor_h, factor_w, factor_h), '
                'The scale_factor with float type has been deprecated. ')
            scale_factors = np.array([scale_factors] * 4, dtype=np.float32)

        num_imgs = len(det_bboxes)
        if all(det_bbox.shape[0] == 0 for det_bbox in det_bboxes):
            segm_results = [[[] for _ in range(self.mask_head.num_classes)]
                            for _ in range(num_imgs)]
        else:
            # if det_bboxes is rescaled to the original image size, we need to
            # rescale it back to the testing scale to obtain RoIs.
            if rescale:
                scale_factors = [
                    torch.from_numpy(scale_factor).to(det_bboxes[0].device)
                    for scale_factor in scale_factors
                ]
            _bboxes = [
                det_bboxes[i][:, :4] *
                scale_factors[i] if rescale else det_bboxes[i][:, :4]
                for i in range(len(det_bboxes))
            ]
            mask_rois = bbox2roi(_bboxes)
            mask_results = self._mask_forward(x, mask_rois)
            mask_pred = mask_results['mask_pred']
            # split batch mask prediction back to each image
            num_mask_roi_per_img = [len(det_bbox) for det_bbox in det_bboxes]
            mask_preds = mask_pred.split(num_mask_roi_per_img, 0)

            # apply mask post-processing to each image individually
            segm_results = []
            for i in range(num_imgs):
                if det_bboxes[i].shape[0] == 0:
                    segm_results.append(
                        [[] for _ in range(self.mask_head.num_classes)])
                else:
                    segm_result = self.mask_head.get_seg_masks(
                        mask_preds[i], _bboxes[i], det_labels[i],
                        self.test_cfg, ori_shapes[i], scale_factors[i],
                        rescale)
                    segm_results.append(segm_result)
        return segm_results

    def simple_test_bboxes(self,
                           x,
                           img_metas,
                           proposals,
                           rcnn_test_cfg,
                           vlm_feat=None,
                           rescale=False):
        rois = bbox2roi(proposals)

        if rois.shape[0] == 0:
            batch_size = len(proposals)
            det_bbox = rois.new_zeros(0, 5)
            det_label = rois.new_zeros((0,), dtype=torch.long)
            if rcnn_test_cfg is None:
                det_bbox = det_bbox[:, :4]
                det_label = rois.new_zeros(
                    (0, self.bbox_head.fc_cls.out_features))
            # There is no proposal in the whole batch
            return [det_bbox] * batch_size, [det_label] * batch_size

        if self.box_refine_with_vlm:
            rois = self._refine_rois_with_vlm(rois, vlm_feat, img_metas)

        bbox_results = self._bbox_forward(x, rois, vlm_feat=vlm_feat)
        img_shapes = tuple(meta['img_shape'] for meta in img_metas)
        scale_factors = tuple(meta['scale_factor'] for meta in img_metas)

        # split batch bbox prediction back to each image
        cls_score = bbox_results['cls_score']
        bbox_pred = bbox_results['bbox_pred']
        num_proposals_per_img = tuple(len(p) for p in proposals)
        rois = rois.split(num_proposals_per_img, 0)
        cls_score = cls_score.split(num_proposals_per_img, 0)

        # some detector with_reg is False, bbox_pred will be None
        if bbox_pred is not None:
            # TODO move this to a sabl_roi_head
            # the bbox prediction of some detectors like SABL is not Tensor
            if isinstance(bbox_pred, torch.Tensor):
                bbox_pred = bbox_pred.split(num_proposals_per_img, 0)
            else:
                bbox_pred = self.bbox_head.bbox_pred_split(
                    bbox_pred, num_proposals_per_img)
        else:
            bbox_pred = (None,) * len(proposals)

        # apply bbox post-processing to each image individually
        det_bboxes = []
        det_labels = []
        for i in range(len(proposals)):
            if rois[i].shape[0] == 0:
                # There is no proposal in the single image
                det_bbox = rois[i].new_zeros(0, 5)
                det_label = rois[i].new_zeros((0,), dtype=torch.long)
                if rcnn_test_cfg is None:
                    det_bbox = det_bbox[:, :4]
                    det_label = rois[i].new_zeros(
                        (0, self.bbox_head.fc_cls.out_features))

            else:
                det_bbox, det_label = self.bbox_head.get_bboxes(
                    rois[i],
                    cls_score[i],
                    bbox_pred[i],
                    img_shapes[i],
                    scale_factors[i],
                    rescale=rescale,
                    cfg=rcnn_test_cfg)
            det_bboxes.append(det_bbox)
            det_labels.append(det_label)
        return det_bboxes, det_labels

    @staticmethod
    def _inverse_transform_boxes_to_original(boxes, img_meta):
        boxes = boxes[:, :4].clone().float()
        img_h, img_w = img_meta['img_shape'][:2]
        if img_meta.get('flip', False):
            direction = img_meta.get('flip_direction', 'horizontal')
            if direction in ('horizontal', 'diagonal'):
                old_x1, old_x2 = boxes[:, 0].clone(), boxes[:, 2].clone()
                boxes[:, 0], boxes[:, 2] = img_w - old_x2, img_w - old_x1
            if direction in ('vertical', 'diagonal'):
                old_y1, old_y2 = boxes[:, 1].clone(), boxes[:, 3].clone()
                boxes[:, 1], boxes[:, 3] = img_h - old_y2, img_h - old_y1
        scale_factor = boxes.new_tensor(img_meta.get('scale_factor', [1.0, 1.0, 1.0, 1.0])).reshape(-1)
        if scale_factor.numel() == 1:
            scale_factor = scale_factor.repeat(4)
        boxes = boxes / scale_factor[:4]
        ori_h, ori_w = img_meta.get('ori_shape', img_meta['img_shape'])[:2]
        boxes[:, [0, 2]].clamp_(0, ori_w)
        boxes[:, [1, 3]].clamp_(0, ori_h)
        return boxes

    @torch.no_grad()
    def _refine_rois_with_vlm(self, rois, vlm_feat, img_metas):
        generic_embed = getattr(self.bbox_head, 'generic_object_embeddings',
                                None)
        if vlm_feat is None or generic_embed is None:
            return rois

        objectness_map = self._get_vlm_objectness_map(vlm_feat)
        num_rois = rois.size(0)
        if num_rois == 0:
            return rois

        img_h, img_w = img_metas[0]['img_shape'][:2]
        _, feat_h, feat_w = objectness_map.shape
        spatial_scale = float(feat_w) / float(img_w)
        resolution = self.box_refine_resolution
        roi_scores = roi_align(
            objectness_map[:, None],
            rois,
            output_size=(resolution, resolution),
            spatial_scale=spatial_scale,
            sampling_ratio=0,
            aligned=False)[:, 0]

        flat_scores = roi_scores.flatten(1)
        num_keep = max(1, int(flat_scores.size(1) * self.box_refine_topk))
        num_keep = min(num_keep, flat_scores.size(1))
        keep_thr = flat_scores.topk(num_keep, dim=1).values[:, -1]
        keep = roi_scores >= keep_thr[:, None, None]

        grid_y = torch.arange(
            resolution, device=rois.device,
            dtype=rois.dtype).view(1, resolution, 1)
        grid_x = torch.arange(
            resolution, device=rois.device,
            dtype=rois.dtype).view(1, 1, resolution)
        inf = rois.new_tensor(float('inf'))
        neg_inf = rois.new_tensor(float('-inf'))
        xs_min = torch.where(keep, grid_x, inf).flatten(1).min(dim=1).values
        ys_min = torch.where(keep, grid_y, inf).flatten(1).min(dim=1).values
        xs_max = torch.where(keep, grid_x, neg_inf).flatten(1).max(dim=1).values
        ys_max = torch.where(keep, grid_y, neg_inf).flatten(1).max(dim=1).values
        valid = torch.isfinite(xs_min) & torch.isfinite(ys_min)
        if not valid.any():
            return rois

        x1, y1, x2, y2 = rois[:, 1], rois[:, 2], rois[:, 3], rois[:, 4]
        old_w = (x2 - x1).clamp(min=1.0)
        old_h = (y2 - y1).clamp(min=1.0)
        old_area = old_w * old_h
        cell_w = old_w / resolution
        cell_h = old_h / resolution

        rx1 = x1 + xs_min * cell_w
        ry1 = y1 + ys_min * cell_h
        rx2 = x1 + (xs_max + 1) * cell_w
        ry2 = y1 + (ys_max + 1) * cell_h

        if self.box_refine_padding > 0:
            pad_x = (rx2 - rx1) * self.box_refine_padding
            pad_y = (ry2 - ry1) * self.box_refine_padding
            rx1 = rx1 - pad_x
            ry1 = ry1 - pad_y
            rx2 = rx2 + pad_x
            ry2 = ry2 + pad_y

        rx1 = rx1.clamp(0, img_w)
        ry1 = ry1.clamp(0, img_h)
        rx2 = rx2.clamp(0, img_w)
        ry2 = ry2.clamp(0, img_h)
        new_area = ((rx2 - rx1).clamp(min=1.0) *
                    (ry2 - ry1).clamp(min=1.0))
        valid = valid & (new_area >= old_area * self.box_refine_min_area_ratio)

        refined_rois = rois.clone()
        blend = self.box_refine_blend
        refined_rois[valid, 1] = x1[valid] * (1 - blend) + rx1[valid] * blend
        refined_rois[valid, 2] = y1[valid] * (1 - blend) + ry1[valid] * blend
        refined_rois[valid, 3] = x2[valid] * (1 - blend) + rx2[valid] * blend
        refined_rois[valid, 4] = y2[valid] * (1 - blend) + ry2[valid] * blend

        return refined_rois

    def _get_vlm_objectness_map(self, vlm_feat):
        generic_embed = self.bbox_head.generic_object_embeddings.type_as(
            vlm_feat)
        vlm_feat = F.normalize(vlm_feat, dim=1, p=2)
        objectness = torch.einsum('bchw,ck->bkhw', vlm_feat, generic_embed[:, 0].unsqueeze(1))
        objectness = objectness.max(dim=1).values
        return objectness

    def _relation_loss(self, student_relation, teacher_relation):
        if self.relation_loss_type == 'l1':
            return F.l1_loss(student_relation, teacher_relation, reduction='mean')
        if self.relation_loss_type == 'mse':
            return F.mse_loss(student_relation, teacher_relation, reduction='mean')
        return F.smooth_l1_loss(student_relation, teacher_relation, reduction='mean')

    def _compute_relation_distill_loss(self, rois, labels, label_weights, bbox_feats, img_metas, gt_bboxes,
                                       sampled_rpn_scores=None, vlm_roi_feats=None):
        zero = bbox_feats.sum() * 0.0
        if not self.relation_distill or self.relation_teacher is None or rois.numel() == 0:
            return zero
        generic_embed = getattr(self.bbox_head, 'generic_object_embeddings', None)
        if vlm_roi_feats is None or generic_embed is None:
            return zero

        vlm_roi_feats = F.normalize(vlm_roi_feats.float(), dim=-1, p=2)
        generic_embed = generic_embed.to(device=vlm_roi_feats.device, dtype=vlm_roi_feats.dtype)
        foreground_scores = vlm_roi_feats @ generic_embed
        foreground_scores = foreground_scores.max(dim=1).values

        bg_index = int(self.bbox_head.background_class_index)
        background_embed = self.bbox_head.all_embed[:, bg_index].to(
            device=vlm_roi_feats.device, dtype=vlm_roi_feats.dtype)
        background_embed = F.normalize(background_embed, dim=0, p=2)
        background_scores = vlm_roi_feats @ background_embed

        candidate_scores = foreground_scores - background_scores
        candidate_mask = (
            (labels == bg_index) &
            (label_weights > 0) &
            (candidate_scores > self.relation_fg_bg_margin)
        )
        if self.relation_fg_score_thr is not None:
            candidate_mask = candidate_mask & (foreground_scores > float(self.relation_fg_score_thr))
        if not candidate_mask.any():
            return zero

        batch_indices = rois[:, 0].long()
        if sampled_rpn_scores is None:
            sampled_rpn_scores = rois.new_ones((rois.size(0),))
        else:
            sampled_rpn_scores = sampled_rpn_scores.to(rois.device, dtype=rois.dtype).reshape(-1)
        per_image_losses = []
        for image_index, img_meta in enumerate(img_metas):
            selected_indices = torch.nonzero(candidate_mask & (batch_indices == image_index), as_tuple=False).squeeze(1)
            if selected_indices.numel() < 2:
                continue
            selected_scores = candidate_scores.to(rois.device, dtype=rois.dtype)[selected_indices]
            selected_scores = selected_scores * sampled_rpn_scores[selected_indices]
            order = selected_scores.argsort(descending=True)
            if self.relation_rpn_pre_topk > 0:
                order = order[:self.relation_rpn_pre_topk]
            selected_indices = selected_indices[order]
            selected_boxes = rois[selected_indices, 1:5].reshape(-1, 4)

            if selected_indices.numel() < 2:
                continue
            image_path = img_meta.get('filename', img_meta.get('ori_filename'))

            image = Image.open(image_path).convert('RGB')
            original_boxes = self._inverse_transform_boxes_to_original(selected_boxes, img_meta)
            widths = original_boxes[:, 2] - original_boxes[:, 0]
            heights = original_boxes[:, 3] - original_boxes[:, 1]
            valid = (widths >= self.relation_min_side) & (heights >= self.relation_min_side)
            selected_indices = selected_indices[valid]
            original_boxes = original_boxes[valid]
            if selected_indices.numel() < 2:
                continue
            if self.relation_max_rois_per_image > 0 and selected_indices.numel() > self.relation_max_rois_per_image:
                selected_indices = selected_indices[:self.relation_max_rois_per_image]
                original_boxes = original_boxes[:self.relation_max_rois_per_image]
            teacher_feats = self.relation_teacher(image, original_boxes).to(bbox_feats.device)
            student_feats = bbox_feats[selected_indices]
            if student_feats.dim() > 2:
                student_feats = student_feats.mean(dim=(-1, -2))
            student_feats = student_feats.flatten(1)
            teacher_feats = F.normalize(teacher_feats.float(), dim=-1)
            student_feats = F.normalize(student_feats.float(), dim=-1)
            teacher_relation = teacher_feats @ teacher_feats.t()
            student_relation = student_feats @ student_feats.t()
            if self.relation_exclude_diagonal:
                num_rois = teacher_relation.size(0)
                off_diagonal = ~torch.eye(num_rois, dtype=torch.bool, device=teacher_relation.device)
                teacher_values = teacher_relation[off_diagonal]
                student_values = student_relation[off_diagonal]
            else:
                teacher_values = teacher_relation.reshape(-1)
                student_values = student_relation.reshape(-1)
            if teacher_values.numel() == 0:
                continue
            per_image_losses.append(self._relation_loss(student_values, teacher_values.detach()))
        relation_loss = zero if len(per_image_losses) == 0 else torch.stack(
            per_image_losses).mean() * self.relation_loss_weight

        return relation_loss

    def _get_sampled_rpn_scores(self, proposal_list, sampling_results, gt_bboxes):
        """Construct RPN scores aligned with bbox2roi([res.bboxes])."""
        sampled_score_list = []
        add_gt_as_proposals = bool(getattr(self.bbox_sampler, 'add_gt_as_proposals', False))

        for image_index, sampling_result in enumerate(sampling_results):
            proposals_i = proposal_list[image_index]

            if proposals_i.size(-1) >= 5:
                proposal_scores_i = proposals_i[:, 4]
            else:
                proposal_scores_i = proposals_i.new_ones(proposals_i.size(0))

            proposal_scores_i = proposal_scores_i.reshape(-1)

            if add_gt_as_proposals:
                num_gt_i = int(gt_bboxes[image_index].size(0))
                gt_scores_i = proposal_scores_i.new_ones(num_gt_i)
                augmented_scores_i = torch.cat([gt_scores_i, proposal_scores_i], dim=0)
            else:
                augmented_scores_i = proposal_scores_i

            pos_inds_i = sampling_result.pos_inds.long()
            neg_inds_i = sampling_result.neg_inds.long()

            if pos_inds_i.numel() > 0:
                pos_max_index = int(pos_inds_i.max().item())
                assert pos_max_index < augmented_scores_i.numel(), (
                    f'Image {image_index}: pos index {pos_max_index} exceeds '
                    f'augmented proposal score length {augmented_scores_i.numel()}. '
                    f'Original proposals={proposal_scores_i.numel()}, '
                    f'GT={gt_bboxes[image_index].size(0)}, '
                    f'add_gt_as_proposals={add_gt_as_proposals}.'
                )

            if neg_inds_i.numel() > 0:
                neg_max_index = int(neg_inds_i.max().item())
                assert neg_max_index < augmented_scores_i.numel(), (
                    f'Image {image_index}: neg index {neg_max_index} exceeds '
                    f'augmented proposal score length {augmented_scores_i.numel()}. '
                    f'Original proposals={proposal_scores_i.numel()}, '
                    f'GT={gt_bboxes[image_index].size(0)}, '
                    f'add_gt_as_proposals={add_gt_as_proposals}.'
                )

            pos_scores_i = augmented_scores_i[pos_inds_i]
            neg_scores_i = augmented_scores_i[neg_inds_i]

            # sampling_result.bboxes 的顺序通常为 pos_bboxes + neg_bboxes
            sampled_scores_i = torch.cat([pos_scores_i, neg_scores_i], dim=0)

            assert sampled_scores_i.numel() == sampling_result.bboxes.size(0), (
                f'Image {image_index}: sampled score count '
                f'{sampled_scores_i.numel()} does not match sampled bbox count '
                f'{sampling_result.bboxes.size(0)}.'
            )

            sampled_score_list.append(sampled_scores_i)

        if len(sampled_score_list) == 0:
            return proposal_list[0].new_zeros((0,))

        sampled_rpn_scores = torch.cat(sampled_score_list, dim=0)
        return sampled_rpn_scores

    def _bbox_forward_train(self, x, sampling_results, gt_bboxes, gt_labels,
                            img_metas, vlm_feat=None, proposal_list=None):
        """Run forward function and calculate loss for box head in training."""
        rois = bbox2roi([res.bboxes for res in sampling_results])

        bbox_results = self._bbox_forward(x, rois, vlm_feat=vlm_feat)

        bbox_targets = self.bbox_head.get_targets(sampling_results, gt_bboxes,
                                                  gt_labels, self.train_cfg)
        labels, label_weights, bbox_targets_, bbox_weights = bbox_targets

        sampled_rpn_scores = self._get_sampled_rpn_scores(proposal_list, sampling_results,
                                                          gt_bboxes) if proposal_list is not None else rois.new_ones(
            (rois.size(0),))
        loss_relation = self._compute_relation_distill_loss(rois, labels, label_weights,
                                                                            bbox_results['bbox_feats'], img_metas,
                                                                            gt_bboxes,
                                                                            sampled_rpn_scores=sampled_rpn_scores,
                                                                            vlm_roi_feats=bbox_results[
                                                                                'vlm_roi_feats'])
        loss_bbox = self.bbox_head.loss(bbox_results['cls_score'],
                                        bbox_results['bbox_pred'], rois,
                                        labels, label_weights, bbox_targets_,
                                        bbox_weights)
        if self.relation_distill:
            loss_bbox['loss_relation_distill'] = loss_relation

        bbox_results.update(loss_bbox=loss_bbox)
        return bbox_results

    def _mask_forward_train(self, x, sampling_results, bbox_feats, gt_masks,
                            img_metas):
        """Run forward function and calculate loss for mask head in
        training."""
        if not self.share_roi_extractor:
            pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
            mask_results = self._mask_forward(x, pos_rois)
        else:
            pos_inds = []
            device = bbox_feats.device
            for res in sampling_results:
                pos_inds.append(
                    torch.ones(
                        res.pos_bboxes.shape[0],
                        device=device,
                        dtype=torch.uint8))
                pos_inds.append(
                    torch.zeros(
                        res.neg_bboxes.shape[0],
                        device=device,
                        dtype=torch.uint8))
            pos_inds = torch.cat(pos_inds)

            mask_results = self._mask_forward(
                x, pos_inds=pos_inds, bbox_feats=bbox_feats)

        mask_targets = self.mask_head.get_targets(sampling_results, gt_masks,
                                                  self.train_cfg)
        pos_labels = torch.cat([res.pos_gt_labels for res in sampling_results])
        loss_mask = self.mask_head.loss(mask_results['mask_pred'],
                                        mask_targets, pos_labels)

        mask_results.update(loss_mask=loss_mask, mask_targets=mask_targets)
        return mask_results

    def _mask_forward(self, x, rois=None, pos_inds=None, bbox_feats=None):
        """Mask head forward function used in both training and testing."""
        assert ((rois is not None) ^
                (pos_inds is not None and bbox_feats is not None))
        if rois is not None:
            mask_feats = self.mask_roi_extractor(
                x[:self.mask_roi_extractor.num_inputs], rois)
            if self.with_shared_head:
                mask_feats = self.shared_head(mask_feats)
        else:
            assert bbox_feats is not None
            mask_feats = bbox_feats[pos_inds]

        mask_pred = self.mask_head(mask_feats)
        mask_results = dict(mask_pred=mask_pred, mask_feats=mask_feats)
        return mask_results

    def _bbox_forward(self, x, rois, vlm_feat=None):
        """Box head forward function used in both training and testing."""
        # TODO: a more flexible way to decide which feature maps to use
        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)
        if self.with_shared_head:
            bbox_feats = self.shared_head(bbox_feats)
        vlm_roi_feats = None
        if vlm_feat is not None:
            vlm_roi_feats = self.vlm_roi_extractor([vlm_feat], rois)[..., 0, 0]
        cls_score, bbox_pred = self.bbox_head(bbox_feats, vlm_roi_feats)

        bbox_results = dict(
            cls_score=cls_score,
            bbox_pred=bbox_pred,
            bbox_feats=bbox_feats,
            vlm_roi_feats=vlm_roi_feats)
        return bbox_results

    def forward_train(self,
                      x,
                      img_metas,
                      proposal_list,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      vlm_feat=None,
                      **kwargs):
        """
        Args:
            x (list[Tensor]): list of multi-level img features.
            img_metas (list[dict]): list of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmdet/datasets/pipelines/formatting.py:Collect`.
            proposals (list[Tensors]): list of region proposals.
            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (list[Tensor]): class indices corresponding to each box
            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss.
            gt_masks (None | Tensor) : true segmentation masks for each box
                used if the architecture supports a segmentation task.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        # assign gts and sample proposals
        if self.with_bbox or self.with_mask:
            num_imgs = len(img_metas)
            if gt_bboxes_ignore is None:
                gt_bboxes_ignore = [None for _ in range(num_imgs)]
            sampling_results = []
            for i in range(num_imgs):
                assign_result = self.bbox_assigner.assign(
                    proposal_list[i], gt_bboxes[i], gt_bboxes_ignore[i],
                    gt_labels[i])
                sampling_result = self.bbox_sampler.sample(
                    assign_result,
                    proposal_list[i],
                    gt_bboxes[i],
                    gt_labels[i],
                    feats=[lvl_feat[i][None] for lvl_feat in x])

                sampling_results.append(sampling_result)

        losses = dict()
        # bbox head forward and loss
        if self.with_bbox:
            bbox_results = self._bbox_forward_train(x, sampling_results,
                                                    gt_bboxes, gt_labels,
                                                    img_metas,
                                                    vlm_feat=vlm_feat,
                                                    proposal_list=proposal_list)
            losses.update(bbox_results['loss_bbox'])

        # mask head forward and loss
        if self.with_mask:
            mask_results = self._mask_forward_train(x, sampling_results,
                                                    bbox_results['bbox_feats'],
                                                    gt_masks, img_metas)
            losses.update(mask_results['loss_mask'])

        return losses


@HEADS.register_module()
class FViTTransferBBoxHead(FViTBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_temperature = kwargs['fixed_temperature']

    def forward(self, x, vlm_box_feats=None):

        all_embed = self.all_embed.type_as(x)

        if vlm_box_feats is not None:
            normalized_vlm_box_feats = F.normalize(vlm_box_feats, dim=-1, p=2)
        else:
            # origin vlm
            normalized_vlm_box_feats = None

        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))

        # separate branches
        x_cls = x
        x_reg = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))
            # x_cls = fc(x_cls)

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        normalized_x_cls = x_cls / x_cls.norm(dim=-1, keepdim=True)

        assert not self.training
        cls_score = normalized_x_cls @ all_embed * self.fixed_temperature
        cls_score = cls_score.softmax(dim=-1)
        vlm_score = normalized_vlm_box_feats @ all_embed * self.vlm_temperature
        vlm_score = vlm_score.softmax(dim=-1)

        cls_score = cls_score ** (1 - self.alpha) * vlm_score ** self.alpha

        return cls_score, bbox_pred
