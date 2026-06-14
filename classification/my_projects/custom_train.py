"""
@Author : Keep_Trying_Go
@Major  : Computer Science and Technology
@Hobby  : Computer Vision
@Time   : 2026/5/23-16:21
@CSDN   : https://blog.csdn.net/Keep_Trying_Go?spm=1010.2135.3001.5421
"""

import os
import mindspore
import numpy as np
from mindspore import nn, context
from mindspore.dataset import ImageFolderDataset
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore.train import LossMonitor  # 仅用于监控 Loss，不影响逻辑
from mindvision.classification.models import mobilenet_v2
from mindvision.dataset import DownLoad

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


from mindspore.dataset import Dataset
import mindspore.dataset as ds
class MyDataset:
    def __init__(self):
        # super().__init__()
        self.data = np.ones((5, 2))
        self.label = np.zeros((5, 1))

    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return len(self.data)

my_dataset = MyDataset()
dataset = ds.GeneratorDataset(source=my_dataset, column_names=["data", "label"], shuffle=True)
dataset = dataset.batch(batch_size=2)


def create_dataset(data_path, batch_size=32, is_train=True):
    # 假设你的数据结构是 data_dir/train/ 和 data_dir/test/
    sub_dir = 'train' if is_train else 'test'
    dataset = ImageFolderDataset(os.path.join(data_path, sub_dir), shuffle=is_train)

    if is_train:
        transform_list = [
            vision.RandomCropDecodeResize(size=224, scale=(0.8, 1.0)),
            vision.RandomHorizontalFlip(prob=0.5),
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            vision.HWC2CHW()
        ]
    else:
        transform_list = [
            vision.Decode(), vision.Resize(size=224),
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            vision.HWC2CHW()
        ]
    # https://www.mindspore.cn/docs/zh-CN/r2.9.0/note/api_mapping/pytorch_diff/DataLoader.html
    dataset = dataset.map(operations=transform_list, input_columns="image")
    dataset = dataset.map(operations=transforms.TypeCast(mindspore.int32), input_columns="label")
    dataset = dataset.batch(batch_size, drop_remainder=True)
    return dataset


data_dir = "/data/myProjects/myDatasets/flower_photos"
train_dataset = create_dataset(data_dir, batch_size=32, is_train=True)
eval_dataset = create_dataset(data_dir, batch_size=32, is_train=False)

def filter_ckpt_parameter(origin_dict, param_filter):
    for key in list(origin_dict.keys()):
        for name in param_filter:
            if name in key:
                print(f"Delete parameter from checkpoint: {key}")
                del origin_dict[key]
                break

# https://mindspore-lab.github.io/mindcv/#major-features
class myMobileNet(nn.Cell):
    def __init__(self, num_classes=5, pretrained=True, img_size=(224, 224)):
        super().__init__()
        self.backbone = mobilenet_v2(num_classes=num_classes, resize=img_size[0])

        if pretrained:
            models_url = "https://download.mindspore.cn/vision/classification/mobilenet_v2_1.0_224.ckpt"
            # dl = DownLoad()
            # ckpt_path = dl.download_url(models_url)  # 自动下载到当前目录
            ckpt_path = r'/data/myProjects/myProjects/mindspore/classification/my_projects/checkpoints/mobilenet_v2_1.0_224.ckpt'
            if ckpt_path is None:
                raise RuntimeError(
                    f"Failed to download pretrained model from {models_url}. "
                    f"Please check your network connection or the URL validity.")

            print(f"Successfully downloaded checkpoint to: {ckpt_path}")
            """
                load_checkpoint 是用来加载 .ckpt 文件的，里面只有模型的参数（权重）。
                load 是用来加载 .mindir 文件的，里面包含了完整的模型结构 + 参数，主要用于推理部署。
            """
            param_dict = mindspore.load_checkpoint(ckpt_path)

            filter_list = [x.name for x in self.backbone.head.classifier.get_parameters()]
            filter_ckpt_parameter(param_dict, filter_list)
            mindspore.load_param_into_net(self.backbone, param_dict)

    def construct(self, x):
        return self.backbone(x)

network = myMobileNet(num_classes=5, pretrained=True)
loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
optimizer = nn.Adam(network.trainable_params(), learning_rate=0.001)

def forward_fn(data, label):
    logits = network(data)
    loss = loss_fn(logits, label)
    return loss


# 使用 value_and_grad 获取梯度计算函数, 这里的 None 表示不对非参数（如 loss_fn 的超参）求导
# optimizer.parameters 是需要更新的参数列表
grad_fn = mindspore.value_and_grad(
    fn=forward_fn,
    grad_position=None,
    weights=optimizer.parameters,
    has_aux=False
)


@mindspore.jit  # 使用 JIT 加速图模式运行
def train_step(data, label):
    loss, grads = grad_fn(data, label)
    optimizer(grads)  # 执行梯度更新
    return loss


def eval_loop(dataset, network, loss_fn):
    network.set_train(False)  # 关闭 Dropout/BatchNorm 的训练行为
    total_loss = 0
    total_correct = 0
    total_samples = 0

    for data, label in dataset.create_tuple_iterator():
        pred = network(data)
        loss = loss_fn(pred, label)

        total_loss += loss.asnumpy() * len(data)
        total_correct += (pred.argmax(1) == label).asnumpy().sum()
        total_samples += len(data)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy

def load_checkpoint(network, optimizer, ckpt_path):
    checkpoint = mindspore.load_checkpoint(ckpt_path)
    # 因为保存时 save_obj=param_dict，所以加载回来的顶层字典直接就是网络参数
    mindspore.load_param_into_net(network, checkpoint)

    # opt_dict = checkpoint.get("optimizer_state")
    # if opt_dict:
    #     mindspore.load_param_into_net(optimizer, opt_dict)

    try:
        opt_param_dict = {}
        for name in checkpoint:
            if name.startswith('momentum') or name.startswith('learning_rate'):
                opt_param_dict[name] = checkpoint[name]
        if opt_param_dict:
            mindspore.load_param_into_net(optimizer, opt_param_dict)
    except:
        print("未加载到优化器状态，将从头开始训练优化器状态...")

    epoch = checkpoint.get("epoch", 0)

    print(f"成功加载模型权重与优化器状态，当前 epoch: {epoch}")
    return epoch

def save_checkpoint(network, optimizer, epoch, output_dir):
    param_dict = network.parameters_dict()
    opt_dict = optimizer.parameters_dict()

    mindspore.save_checkpoint(
        save_obj=param_dict,
        ckpt_file_name=os.path.join(output_dir, f'checkpoint_{str(epoch)}.ckpt'),
        append_dict={"epoch": epoch, "optimizer_state": opt_dict}
    )

print("========== 开始自定义训练循环 ==========")
loss_monitor = LossMonitor(per_print_times=50)
epochs = 100

init_acc = 0.
init_loss = np.inf
train_loss = 0
output_dir = r'./checkpoints'
resume_path = None
start_epoch = 0

if resume_path:
    start_epoch = load_checkpoint(network, optimizer, ckpt_path=resume_path)


for epoch in range(start_epoch , epochs):
    network.set_train(True)
    step = 0
    for data, label in train_dataset.create_tuple_iterator():
        step += 1
        loss = train_step(data, label)
        train_loss += loss
        # loss_monitor.step_end(run_context={"net_outputs": loss, "num_step": step})
        if step % 50 == 0:
            print(f"Epoch: [{epoch + 1}/{epochs}], Step: {step}, Train Loss: {train_loss / step:.4f}")

    val_loss, val_acc = eval_loop(eval_dataset, network, loss_fn)
    if init_loss > val_loss or val_acc > init_acc:
        init_loss = val_loss if init_loss > val_loss else init_loss
        init_acc = val_acc if init_acc < val_acc else init_acc
        save_checkpoint(network, optimizer, epoch, output_dir)

    print(f"Epoch: {epoch + 1}, Train Loss: {(train_loss / len(train_dataset)):.4f}, "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

print("========== 训练完成 ==========")