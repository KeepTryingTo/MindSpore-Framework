import numpy as np

import mindspore as ms
import mindspore.numpy as mnp
from mindspore import Tensor, nn, ops

from mindyolo.models.registry import register_model
from .focal_loss import BCEWithLogitsLoss, FocalLoss, smooth_BCE
from .iou_loss import batch_box_iou, bbox_iou

CLIP_VALUE = 1000.0
EPS = 1e-7

__all__ = ["YOLOv3Loss"]


@register_model
class YOLOv3Loss(nn.Cell):
    """
    YOLOv3 / YOLOv7 风格的多尺度检测损失
    包含：
        - CIoU Box Loss
        - Objectness Loss（带 IoU 调制）
        - Classification Loss（支持 Focal + Label Smoothing）
        - Anchor 匹配（跨网格偏移）
    """

    def __init__(
        self,
        box,
        obj,
        cls,
        anchor_t,
        label_smoothing,
        fl_gamma,
        cls_pw,
        obj_pw,
        anchors,
        stride,
        nc,
        **kwargs
    ):
        super(YOLOv3Loss, self).__init__()

        # ---------- 超参数 ----------
        self.hyp_box = box       # box loss weight
        self.hyp_obj = obj       # obj loss weight
        self.hyp_cls = cls       # cls loss weight
        self.hyp_anchor_t = anchor_t  # anchor matching ratio threshold
        self.nc = nc             # num classes
        self.na = len(anchors[0]) // 2  # anchors per scale
        self.nl = len(anchors)          # num detection layers (P3-P5)

        # ---------- Anchor & Stride ----------
        stride = np.array(stride)
        anchors = np.array(anchors).reshape((self.nl, -1, 2))
        # Anchor 缩放到 grid 尺度（除以 stride）
        anchors = anchors / stride.reshape((-1, 1, 1))

        self.stride = Tensor(stride, ms.int32)
        self.anchors = Tensor(anchors, ms.float32)

        # ---------- Label Smoothing ----------
        # 正样本 cp ≈ 1−ε，负样本 cn ≈ ε
        self.cp, self.cn = smooth_BCE(eps=label_smoothing)

        # ---------- Focal Loss / BCE ----------
        g = fl_gamma
        if g > 0:
            BCEcls = FocalLoss(bce_pos_weight=Tensor([cls_pw], ms.float32), gamma=g)
            BCEobj = FocalLoss(bce_pos_weight=Tensor([obj_pw], ms.float32), gamma=g)
        else:
            BCEcls = BCEWithLogitsLoss(bce_pos_weight=Tensor([cls_pw], ms.float32))
            BCEobj = BCEWithLogitsLoss(bce_pos_weight=Tensor([obj_pw], ms.float32))

        # ---------- 多尺度损失平衡 ----------
        # 小目标层权重更大，防止梯度被淹没
        _balance = {3: [4.0, 1.0, 0.4]}.get(
            self.nl, [4.0, 1.0, 0.25, 0.06, 0.02]
        )
        self.balance = ms.Parameter(
            Tensor(_balance, ms.float32), requires_grad=False
        )

        self.BCEcls, self.BCEobj = BCEcls, BCEobj
        self.gr = 1.0  # IoU 调制系数（grid ratio）

        # ---------- 网格偏移量 ----------
        # 用于跨网格匹配（左 / 右 / 上 / 下）
        self._off = Tensor(
            [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]],
            dtype=ms.float32,
        )

        # ---------- 日志字段 ----------
        self.loss_item_name = ["loss", "lbox", "lobj", "lcls"]

    def construct(self, p, targets, imgs):
        """
        Forward loss computation

        Args:
            p (List[Tensor]): 多尺度预测结果
            targets (Tensor): GT (batch_id, cls, x, y, w, h)
            imgs: 输入图像（此处未直接使用）

        Returns:
            total_loss, loss_items
        """
        lcls, lbox, lobj = get_tensor(0.0), get_tensor(0.0), get_tensor(0.0)

        # ---------- Build Targets ----------
        tcls, tbox, indices, anchors, tmasks = self.build_targets(p, targets)
        tcls, tbox, indices, anchors, tmasks = (
            ops.stop_gradient(x) for x in (tcls, tbox, indices, anchors, tmasks)
        )

        # ---------- 逐层计算 Loss ----------
        for layer_index, pi in enumerate(p):
            tmask = tmasks[layer_index]

            # 解包索引：(image, anchor, grid_y, grid_x)
            b, a, gj, gi = ops.split(
                indices[layer_index] * tmask[None, :], 1, axis=0
            )
            b, a, gj, gi = b.view(-1), a.view(-1), gj.view(-1), gi.view(-1)

            # 初始化 target obj
            tobj = ops.zeros(pi.shape[:4], pi.dtype)

            n = b.shape[0]
            if n:
                # ---------- Gather 正样本预测 ----------
                _meta_pred = pi[b, a, gj, gi]
                pxy, pwh, _, pcls = (
                    _meta_pred[:, :2],
                    _meta_pred[:, 2:4],
                    _meta_pred[:, 4:5],
                    _meta_pred[:, 5:],
                )

                # ---------- Box Regression ----------
                pxy = ops.Sigmoid()(pxy) * 2 - 0.5
                pwh = (ops.Sigmoid()(pwh) * 2) ** 2 * anchors[layer_index]
                pbox = ops.concat((pxy, pwh), 1)

                # CIoU Loss
                iou = bbox_iou(pbox, tbox[layer_index], CIoU=True).squeeze()
                lbox += (
                    (1.0 - iou) * tmask
                ).sum() / tmask.astype(iou.dtype).sum().clip(1, None)

                # ---------- Objectness ----------
                iou = ops.stop_gradient(iou)
                tobj[b, a, gj, gi] = (
                    (1.0 - self.gr) + self.gr * iou.clip(0, None)
                ) * tmask

                # ---------- Classification ----------
                if self.nc > 1:
                    t = ops.fill(pcls.dtype, pcls.shape, self.cn)
                    t[mnp.arange(n), tcls[layer_index]] = self.cp
                    lcls += self.BCEcls(
                        pcls, t, ops.tile(tmask[:, None], (1, t.shape[-1]))
                    )

            # ---------- Obj Loss ----------
            obji = self.BCEobj(pi[..., 4], tobj)
            lobj += obji * self.balance[layer_index]

        # ---------- 加权总 Loss ----------
        lbox *= self.hyp_box
        lobj *= self.hyp_obj
        lcls *= self.hyp_cls

        bs = p[0].shape[0]
        loss = lbox + lobj + lcls

        return loss * bs, ops.stop_gradient(
            ops.stack((loss, lbox, lobj, lcls))
        )

    def build_targets(self, p, targets):
        """
        构造 YOLO 训练 Target：
        - Anchor 匹配
        - 跨网格偏移
        - 正负样本分配
        """
        targets = targets.view(-1, 6)
        mask_t = targets[:, 1] >= 0

        na, nt = self.na, targets.shape[0]
        tcls, tbox, indices, anch, tmasks = (), (), (), (), ()

        gain = ops.ones(7, ms.int32)
        ai = ops.tile(mnp.arange(na).view(-1, 1), (1, nt))
        ai = ops.cast(ai, targets.dtype)

        # 将 GT 复制 na 份，并附加 anchor index
        targets = ops.concat(
            (ops.tile(targets, (na, 1, 1)), ai[:, :, None]), 2
        )

        g = 0.5  # offset bias
        off = ops.cast(self._off, targets.dtype) * g

        for i in range(self.nl):
            anchors, shape = self.anchors[i], p[i].shape
            gain[2:6] = get_tensor(shape, targets.dtype)[[3, 2, 3, 2]]

            # GT → grid 坐标
            t = targets * gain

            # ---------- Anchor 匹配 ----------
            r = t[..., 4:6] / anchors[:, None]
            j = ops.maximum(r, 1 / r).max(2) < self.hyp_anchor_t
            mask_m_t = ops.logical_and(j, mask_t[None, :]).view(-1)

            t = t.view(-1, 7)

            # ---------- 跨网格偏移 ----------
            gxy = t[:, 2:4]
            gxi = gain[[2, 3]] - gxy

            jk = ops.logical_and((gxy % 1 < g), (gxy > 1))
            lm = ops.logical_and((gxi % 1 < g), (gxi > 1))
            j, k = jk[:, 0], jk[:, 1]
            l, m = lm[:, 0], lm[:, 1]

            # 使用 3 种 offset（中心 / 左-右 / 上-下）
            tag1, tag2 = ops.identity(j), ops.identity(k)
            tag1, tag2 = ops.tile(tag1[:, None], (1, 2)), ops.tile(tag2[:, None], (1, 2))
            center = ops.ones_like(j)
            j = ops.stack((center, j, k))

            t = ops.tile(t, (3, 1, 1)).view(-1, 7)
            mask_m_t = (
                ops.cast(j, ms.int32)
                * ops.cast(mask_m_t[None, :], ms.int32)
            ).view(-1)

            offsets = ops.zeros_like(gxy)[None, :, :] + off[:, None, :]
            offsets_new = ops.zeros((3,) + offsets.shape[1:], offsets.dtype)
            offsets_new[1] = ops.select(tag1.astype(ms.bool_), offsets[1], offsets[3])
            offsets_new[2] = ops.select(tag2.astype(ms.bool_), offsets[2], offsets[4])
            offsets = offsets_new.view(-1, 2)

            # ---------- 构造最终 target ----------
            b, c = ops.cast(t[:, 0], ms.int32), ops.cast(t[:, 1], ms.int32)
            gxy, gwh = t[:, 2:4], t[:, 4:6]
            a = ops.cast(t[:, 6], ms.int32)

            gij = ops.cast(gxy - offsets, ms.int32)
            gi, gj = gij[:, 0], gij[:, 1]
            gi = gi.clip(0, shape[3] - 1)
            gj = gj.clip(0, shape[2] - 1)

            indices += (ops.stack((b, a, gj, gi)),)
            tbox += (ops.concat((gxy - gij, gwh), 1),)
            anch += (anchors[a],)
            tcls += (c,)
            tmasks += (mask_m_t,)

        return (
            ops.stack(tcls),
            ops.stack(tbox),
            ops.stack(indices),
            ops.stack(anch),
            ops.stack(tmasks),
        )


# ---------- Utility ----------
@ops.constexpr
def get_tensor(x, dtype=ms.float32):
    return Tensor(x, dtype)