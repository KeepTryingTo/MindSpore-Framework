"""
@Author : Keep_Trying_Go
@Major  : Computer Science and Technology
@Hobby  : Computer Vision
@Time   : 2026/5/23-16:07
@CSDN   : https://blog.csdn.net/Keep_Trying_Go?spm=1010.2135.3001.5421
"""

import os
import mindspore
from mindspore import nn, context
from mindspore.dataset import ImageFolderDataset
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore.train import Model, LossMonitor, Accuracy
from mindvision.classification.models import mobilenet_v2
from mindvision.dataset import DownLoad
from mindspore.train import CheckpointConfig, EarlyStopping, ModelCheckpoint

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

def create_dataset(data_path, batch_size=32, is_train=True):

    if is_train:
        data_path = os.path.join(data_path, 'train')
    else:
        data_path = os.path.join(data_path, 'test')

    dataset = ImageFolderDataset(data_path, shuffle=is_train)


    if is_train:
        transform_list = [
            vision.RandomCropDecodeResize(size=224, scale=(0.8, 1.0)),
            vision.RandomHorizontalFlip(prob=0.5),
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # MobileNet 官方归一化参数
            vision.HWC2CHW()
        ]
    else:
        transform_list = [
            vision.Decode(),
            vision.Resize(size=224),
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            vision.HWC2CHW()
        ]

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

class myMobileNet(nn.Cell):
    def __init__(self, num_classes = 5, pretrained = True, img_size = (224, 224)):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.img_size = img_size
        self.backbone = mobilenet_v2(num_classes=self.num_classes, resize=self.img_size[0])

        if self.pretrained:
            models_url = "https://download.mindspore.cn/vision/classification/mobilenet_v2_1.0_224.ckpt"
            # dl = DownLoad()
            # ckpt_path = dl.download_url(models_url)  # 自动下载到当前目录
            ckpt_path = r'/data/myProjects/myProjects/mindspore/classification/my_projects/checkpoints/mobilenet_v2_1.0_224.ckpt'
            if ckpt_path is None:
                raise RuntimeError(
                    f"Failed to download pretrained model from {models_url}. "
                    f"Please check your network connection or the URL validity.")

            print(f"Successfully downloaded checkpoint to: {ckpt_path}")
            # 模型权重参数
            param_dict = mindspore.load_checkpoint(ckpt_path)

            filter_list = [x.name for x in self.backbone.head.classifier.get_parameters()]
            filter_ckpt_parameter(param_dict, filter_list)

            mindspore.load_param_into_net(self.backbone, param_dict)


    def construct(self, x):
        return self.backbone(x)

loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')

network = myMobileNet(num_classes=5, img_size=(224, 224), pretrained=True)
optimizer = nn.Adam(params=network.trainable_params(), learning_rate=0.001)

# 每训练完 1 个 epoch 保存一次模型，最多保留 2 个模型文件
config_ckpt = CheckpointConfig(
    save_checkpoint_steps=len(train_dataset),  # 一个 epoch 的 step 数量
    keep_checkpoint_max=2
)
ckpt_cb = ModelCheckpoint(
    prefix="mobilenet_v2_finetune",  # 保存的文件名前缀
    directory="./checkpoints",       # 保存的文件夹路径
    config=config_ckpt
)

early_cb = EarlyStopping(
    monitor='eval_loss',
    patience=5,
    verbose=True
)

model = Model(
    network,
    loss_fn=loss_fn,
    optimizer=optimizer,
    metrics={"accuracy": Accuracy()}
)
print("========== 开始基于 MobileNetV2 微调训练 ==========")
lossmonitor = LossMonitor(per_print_times=5)

model.train(
    epoch=50,
    train_dataset=train_dataset,
    callbacks=[lossmonitor, ckpt_cb, early_cb]  # 将所有回调函数放在同一个列表中
)


print("========== 开始评估 ==========")
acc = model.eval(eval_dataset)
print(f"评估结果: {acc}")