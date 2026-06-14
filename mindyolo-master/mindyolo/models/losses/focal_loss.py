import mindspore as ms
from mindspore import nn, ops


def smooth_BCE(eps=0.1):
    """
    Return positive, negative label smoothing BCE targets,
    https://github.com/ultralytics/yolov3/issues/238#issuecomment-598028441
    """
    return 1.0 - 0.5 * eps, 0.5 * eps


class FocalLoss(nn.Cell):
    """
    Focal Loss for Dense Object Detection, https://arxiv.org/pdf/1708.02002v2.pdf

    参数:
        • bce_weight (Tensor, 可选): 应用于每个批次元素的 BCEWithLogitsLoss 损失的重新缩放权重。
          如果非 None，它可以广播为一个形状与 logits 相同的张量，数据类型必须为 float16 或 float32。默认值: None。
        • bce_pos_weight (Tensor, 可选): 用于 BCEWithLogitsLoss 的正样本权重。
          必须是一个长度等于类别数量的向量。如果非 None，它必须能够广播为一个形状与 logits 相同的张量，数据类型必须为 float16
          或 float32。默认值: None。
        • gamma: 交叉熵损失的调制因子 (1 − pt)^gamma，用于可调焦点的 focal loss。默认值: 1.5
        • alpha: focal loss 的 alpha 平衡变体。默认值: 0.25
        • reduction (str): 应用于损失的计算方式。可选值包括 'mean'、'sum' 和 'none'。
          如果为 'none'，则不执行计算。默认值: 'mean'。
    """

    def __init__(self, bce_weight=None, bce_pos_weight=None, gamma=1.5, alpha=0.25, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.loss_fcn = nn.BCEWithLogitsLoss(
            weight=bce_weight,
            pos_weight=bce_pos_weight,
            reduction="none"
        )
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction  # default mean
        assert self.loss_fcn.reduction == "none"  # required to apply FL to each element

    def construct(self, pred, true, mask=None):
        ori_dtype = pred.dtype
        loss = self.loss_fcn(pred.astype(ms.float32), true.astype(ms.float32))

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = ops.sigmoid(pred)  # prob from logits
        p_t = true * pred_prob + (1 - true) * (1 - pred_prob)
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= alpha_factor * modulating_factor

        if mask is not None:
            loss *= mask

        if self.reduction == "mean":
            if mask is not None:
                return (loss.sum() / mask.astype(loss.dtype).sum().clip(1, None)).astype(ori_dtype)
            return loss.mean().astype(ori_dtype)
        elif self.reduction == "sum":
            return loss.sum().astype(ori_dtype)
        else:  # 'none'
            return loss.astype(ori_dtype)


class BCEWithLogitsLoss(nn.Cell):
    def __init__(self, bce_weight=None, bce_pos_weight=None, reduction="mean"):
        """
        对输入的 logits 应用 sigmoid 激活函数，并使用给定的 logits 计算其与标签之间的二元交叉熵。

        参数说明：
        • bce_weight (Tensor, 可选)：应用于每个批次元素损失的重缩放权重。如果非 None，它可以广播为形状与 logits 相同的张量，
             数据类型必须为 float16 或 float32。默认值：None。
        • bce_pos_weight (Tensor, 可选)：正样本的权重。必须是长度与类别数相等的向量。如果非 None，它必须能广播为形状与 logits
            相同的张量，数据类型必须为 float16 或 float32。默认值：None。
        • reduction (str)：应用于损失的计算方式。可选值为 'mean'、'sum' 和 'none'。如果为 'none'，则不执行计算。默认值：'mean'。
        """

        super(BCEWithLogitsLoss, self).__init__()
        self.loss_fcn = nn.BCEWithLogitsLoss(
            weight=bce_weight,
            pos_weight=bce_pos_weight,
            reduction="none"
        )
        self.reduction = reduction  # default mean
        assert self.loss_fcn.reduction == "none"  # required to apply FL to each element

    def construct(self, pred, true, mask=None):
        ori_dtype = pred.dtype
        loss = self.loss_fcn(pred.astype(ms.float32), true.astype(ms.float32))

        if mask is not None:
            loss *= mask

        if self.reduction == "mean":
            if mask is not None:
                return (loss.sum() / mask.astype(loss.dtype).sum().clip(1, None)).astype(ori_dtype)
            return loss.mean().astype(ori_dtype)
        elif self.reduction == "sum":
            return loss.sum().astype(ori_dtype)
        else:  # 'none'
            return loss.astype(ori_dtype)
