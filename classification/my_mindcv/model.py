"""
@Author : Keep_Trying_Go
@Major  : Computer Science and Technology
@Hobby  : Computer Vision
@Time   : 2026/5/24-14:03
@CSDN   : https://blog.csdn.net/Keep_Trying_Go?spm=1010.2135.3001.5421
"""
import mindcv
# create a dataset
dataset = mindcv.create_dataset('cifar10', download=True)
# create a model
network = mindcv.create_model('resnet50', pretrained=True)

# List and find a pretrained vision model
mindcv.list_models("swin*", pretrained=True)
# Create the model object
network = mindcv.create_model('swin_tiny', pretrained=True)