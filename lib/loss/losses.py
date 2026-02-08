# ------------------------------------------------------------------------------
# Portions of this code are from
# CornerNet (https://github.com/princeton-vl/CornerNet)
# Copyright (c) 2018, University of Michigan
# Licensed under the BSD 3-Clause License
# ------------------------------------------------------------------------------
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
from lib.utils.utils import _transpose_and_gather_feat
import torch.nn.functional as F


def _slow_neg_loss(pred, gt):
    '''focal loss from CornerNet'''
    pos_inds = gt.eq(1)
    neg_inds = gt.lt(1)

    neg_weights = torch.pow(1 - gt[neg_inds], 4)

    loss = 0
    pos_pred = pred[pos_inds]
    neg_pred = pred[neg_inds]

    pos_loss = torch.log(pos_pred) * torch.pow(1 - pos_pred, 2)
    neg_loss = torch.log(1 - neg_pred) * torch.pow(neg_pred, 2) * neg_weights

    num_pos = pos_inds.float().sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if pos_pred.nelement() == 0:
        loss = loss - neg_loss
    else:
        loss = loss - (pos_loss + neg_loss) / num_pos
    return loss


def _neg_loss(pred, gt):
    ''' Modified focal loss. Exactly the same as CornerNet.
        Runs faster and costs a little bit more memory
      Arguments:
        pred (batch x c x h x w)
        gt_regr (batch x c x h x w)
    '''
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()

    neg_weights = torch.pow(1 - gt, 4)

    loss = 0

    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

    num_pos = pos_inds.float().sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        loss = loss - neg_loss
    else:
        loss = loss - (pos_loss + neg_loss) / num_pos
    return loss


def _not_faster_neg_loss(pred, gt):
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()
    num_pos = pos_inds.float().sum()
    neg_weights = torch.pow(1 - gt, 4)

    loss = 0
    trans_pred = pred * neg_inds + (1 - pred) * pos_inds
    weight = neg_weights * neg_inds + pos_inds
    all_loss = torch.log(1 - trans_pred) * torch.pow(trans_pred, 2) * weight
    all_loss = all_loss.sum()

    if num_pos > 0:
        all_loss /= num_pos
    loss -= all_loss
    return loss


def _slow_reg_loss(regr, gt_regr, mask):
    num = mask.float().sum()
    mask = mask.unsqueeze(2).expand_as(gt_regr)

    regr = regr[mask]
    gt_regr = gt_regr[mask]

    regr_loss = nn.functional.smooth_l1_loss(regr, gt_regr, size_average=False)
    regr_loss = regr_loss / (num + 1e-4)
    return regr_loss


def _reg_loss(regr, gt_regr, mask):
    ''' L1 regression loss
      Arguments:
        regr (batch x max_objects x dim)
        gt_regr (batch x max_objects x dim)
        mask (batch x max_objects)
    '''
    num = mask.float().sum()
    mask = mask.unsqueeze(2).expand_as(gt_regr).float()

    regr = regr * mask
    gt_regr = gt_regr * mask

    regr_loss = nn.functional.smooth_l1_loss(regr, gt_regr, size_average=False)
    regr_loss = regr_loss / (num + 1e-4)
    return regr_loss

def _ciou_loss(pred_bboxes, gt_bboxes, eps=1e-7):
    # pred_bboxes, gt_bboxes: [N, 4] in (x1, y1, x2, y2)
    x1, y1, x2, y2 = pred_bboxes.unbind(-1)
    x1g, y1g, x2g, y2g = gt_bboxes.unbind(-1)

    # Intersection
    xx1 = torch.max(x1, x1g)
    yy1 = torch.max(y1, y1g)
    xx2 = torch.min(x2, x2g)
    yy2 = torch.min(y2, y2g)
    ww = (xx2 - xx1).clamp(min=0)
    hh = (yy2 - yy1).clamp(min=0)
    inter = ww * hh

    # Unions
    w = x2 - x1
    h = y2 - y1
    wg = x2g - x1g
    hg = y2g - y1g
    union = w * h + wg * hg - inter + eps

    iou = inter / union

    # Enclosing boxes
    xx2 = torch.min(x2, x2g)
    yy2 = torch.min(y2, y2g)
    xx1 = torch.max(x1, x1g)
    yy1 = torch.max(y1, y1g)
    cw = xx2 - xx1
    ch = yy2 - yy1
    c2 = cw ** 2 + ch ** 2 + eps

    # Centers distance
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    center_xg = (x1g + x2g) / 2
    center_yg = (y1g + y2g) / 2
    rho2 = (center_x - center_xg) ** 2 + (center_y - center_yg) ** 2

    # Aspect ratio penalty
    v = (4 / (torch.pi ** 2)) * torch.pow(torch.atan(wg / (hg + eps)) - torch.atan(w / (h + eps)), 2)

    alpha = v / (1 - iou + v + eps)

    # CIOU
    ciou = iou - (rho2 / c2) - alpha * v

    return 1 - ciou

class CIoULoss(nn.Module):
    def __init__(self):
        super(CIoULoss, self).__init__()

    def forward(self, pred_wh, mask, ind, gt_wh, pred_reg, gt_reg):
        # pred_wh: [b, 2, h, w]
        # pred_reg: [b, 2, h, w]
        # mask: [b, max_objs]
        # ind: [b, max_objs]
        # gt_wh: [b, max_objs, 2]
        # gt_reg: [b, max_objs, 2]

        # Get feat dimensions
        feat_h = pred_wh.size(2)
        feat_w = pred_wh.size(3)

        # Now gather
        pred_wh = _transpose_and_gather_feat(pred_wh, ind)  # [b, max_objs, 2]
        pred_reg = _transpose_and_gather_feat(pred_reg, ind)  # [b, max_objs, 2]

        # Low res grid
        low_res_x = (ind % feat_w).float() + 0.5
        low_res_y = (ind // feat_w).float() + 0.5

        # Pred centers
        pred_center_x = low_res_x + pred_reg[:, :, 0]
        pred_center_y = low_res_y + pred_reg[:, :, 1]

        # Gt centers
        gt_center_x = low_res_x + gt_reg[:, :, 0]
        gt_center_y = low_res_y + gt_reg[:, :, 1]

        # Pred bboxes
        pred_x1 = pred_center_x - pred_wh[:, :, 0] / 2
        pred_y1 = pred_center_y - pred_wh[:, :, 1] / 2
        pred_x2 = pred_center_x + pred_wh[:, :, 0] / 2
        pred_y2 = pred_center_y + pred_wh[:, :, 1] / 2
        pred_bboxes = torch.stack([pred_x1, pred_y1, pred_x2, pred_y2], dim=2)  # [b, max_objs, 4]

        # Gt bboxes
        gt_x1 = gt_center_x - gt_wh[:, :, 0] / 2
        gt_y1 = gt_center_y - gt_wh[:, :, 1] / 2
        gt_x2 = gt_center_x + gt_wh[:, :, 0] / 2
        gt_y2 = gt_center_y + gt_wh[:, :, 1] / 2
        gt_bboxes = torch.stack([gt_x1, gt_y1, gt_x2, gt_y2], dim=2)  # [b, max_objs, 4]

        # Compute CIOU loss for all, then mask
        b, m = pred_bboxes.size(0), pred_bboxes.size(1)
        loss = _ciou_loss(pred_bboxes.view(-1, 4), gt_bboxes.view(-1, 4))
        loss = loss.view(b, m)

        mask = mask.float()

        loss = (loss * mask).sum() / (mask.sum() + 1e-4)

        return loss

class FocalLoss(nn.Module):
    '''nn.Module warpper for focal loss'''

    def __init__(self):
        super(FocalLoss, self).__init__()
        self.neg_loss = _neg_loss

    def forward(self, out, target):
        return self.neg_loss(out, target)


class RegLoss(nn.Module):
    '''Regression loss for an output tensor
      Arguments:
        output (batch x dim x h x w)
        mask (batch x max_objects)
        ind (batch x max_objects)
        target (batch x max_objects x dim)
    '''

    def __init__(self):
        super(RegLoss, self).__init__()

    def forward(self, output, mask, ind, target):
        pred = _transpose_and_gather_feat(output, ind)
        loss = _reg_loss(pred, target, mask)
        return loss


class RegL1Loss(nn.Module):
    def __init__(self):
        super(RegL1Loss, self).__init__()

    def forward(self, output, mask, ind, target):
        pred = _transpose_and_gather_feat(output, ind)
        mask = mask.unsqueeze(2).expand_as(pred).float()
        # loss = F.l1_loss(pred * mask, target * mask, reduction='elementwise_mean')
        loss = F.l1_loss(pred * mask, target * mask, size_average=False)
        loss = loss / (mask.sum() + 1e-4)
        return loss


class NormRegL1Loss(nn.Module):
    def __init__(self):
        super(NormRegL1Loss, self).__init__()

    def forward(self, output, mask, ind, target):
        pred = _transpose_and_gather_feat(output, ind)
        mask = mask.unsqueeze(2).expand_as(pred).float()
        # loss = F.l1_loss(pred * mask, target * mask, reduction='elementwise_mean')
        pred = pred / (target + 1e-4)
        target = target * 0 + 1
        loss = F.l1_loss(pred * mask, target * mask, size_average=False)
        loss = loss / (mask.sum() + 1e-4)
        return loss


class RegWeightedL1Loss(nn.Module):
    def __init__(self):
        super(RegWeightedL1Loss, self).__init__()

    def forward(self, output, mask, ind, target):
        pred = _transpose_and_gather_feat(output, ind)
        mask = mask.float()
        # loss = F.l1_loss(pred * mask, target * mask, reduction='elementwise_mean')
        loss = F.l1_loss(pred * mask, target * mask, size_average=False)
        loss = loss / (mask.sum() + 1e-4)
        return loss


class L1Loss(nn.Module):
    def __init__(self):
        super(L1Loss, self).__init__()

    def forward(self, output, mask, ind, target):
        pred = _transpose_and_gather_feat(output, ind)
        mask = mask.unsqueeze(2).expand_as(pred).float()
        loss = F.l1_loss(pred * mask, target * mask, reduction='elementwise_mean')
        return loss


class BinRotLoss(nn.Module):
    def __init__(self):
        super(BinRotLoss, self).__init__()

    def forward(self, output, mask, ind, rotbin, rotres):
        pred = _transpose_and_gather_feat(output, ind)
        loss = compute_rot_loss(pred, rotbin, rotres, mask)
        return loss


def compute_res_loss(output, target):
    return F.smooth_l1_loss(output, target, reduction='elementwise_mean')


# TODO: weight
def compute_bin_loss(output, target, mask):
    mask = mask.expand_as(output)
    output = output * mask.float()
    return F.cross_entropy(output, target, reduction='elementwise_mean')


def compute_rot_loss(output, target_bin, target_res, mask):
    # output: (B, 128, 8) [bin1_cls[0], bin1_cls[1], bin1_sin, bin1_cos,
    #                 bin2_cls[0], bin2_cls[1], bin2_sin, bin2_cos]
    # target_bin: (B, 128, 2) [bin1_cls, bin2_cls]
    # target_res: (B, 128, 2) [bin1_res, bin2_res]
    # mask: (B, 128, 1)
    # import pdb; pdb.set_trace()
    output = output.view(-1, 8)
    target_bin = target_bin.view(-1, 2)
    target_res = target_res.view(-1, 2)
    mask = mask.view(-1, 1)
    loss_bin1 = compute_bin_loss(output[:, 0:2], target_bin[:, 0], mask)
    loss_bin2 = compute_bin_loss(output[:, 4:6], target_bin[:, 1], mask)
    loss_res = torch.zeros_like(loss_bin1)
    if target_bin[:, 0].nonzero().shape[0] > 0:
        idx1 = target_bin[:, 0].nonzero()[:, 0]
        valid_output1 = torch.index_select(output, 0, idx1.long())
        valid_target_res1 = torch.index_select(target_res, 0, idx1.long())
        loss_sin1 = compute_res_loss(
            valid_output1[:, 2], torch.sin(valid_target_res1[:, 0]))
        loss_cos1 = compute_res_loss(
            valid_output1[:, 3], torch.cos(valid_target_res1[:, 0]))
        loss_res += loss_sin1 + loss_cos1
    if target_bin[:, 1].nonzero().shape[0] > 0:
        idx2 = target_bin[:, 1].nonzero()[:, 0]
        valid_output2 = torch.index_select(output, 0, idx2.long())
        valid_target_res2 = torch.index_select(target_res, 0, idx2.long())
        loss_sin2 = compute_res_loss(
            valid_output2[:, 6], torch.sin(valid_target_res2[:, 1]))
        loss_cos2 = compute_res_loss(
            valid_output2[:, 7], torch.cos(valid_target_res2[:, 1]))
        loss_res += loss_sin2 + loss_cos2
    return loss_bin1 + loss_bin2 + loss_res

def _main_test():
    # Set up parameters
    batch_size = 2
    channels = 2  # For wh and reg
    feat_h = 512
    feat_w = 512
    max_objs = 3

    # Create sample tensors
    pred_wh = torch.rand(batch_size, channels, feat_h, feat_w)
    pred_reg = torch.rand(batch_size, channels, feat_h, feat_w)

    ind = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.long)  # [b, max_objs]
    mask = torch.tensor([[1, 1, 0], [1, 0, 1]], dtype=torch.uint8)  # [b, max_objs]

    gt_wh = torch.rand(batch_size, max_objs, channels)
    gt_reg = torch.rand(batch_size, max_objs, channels)

    # Instantiate the loss
    ciou = CIoULoss()

    # Compute loss
    loss = ciou(pred_wh, mask, ind, gt_wh, pred_reg, gt_reg)

    print(f"Computed CIOU Loss: {loss.item()}")

if __name__ == "__main__":
    _main_test()
