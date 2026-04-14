import torch.nn as nn
from torchvision import models

def get_model(num_classes):
    # Start from a ResNet-18 pretrained on ImageNet so we reuse general
    # visual features instead of training the entire network from scratch.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # This block would have frozen the pretrained backbone and trained only
    # the final classifier layer. However, significantly better results were obtained
    # with it commented out.

    # for param in model.parameters():
    #     param.requires_grad = False

    # Replace the final classification layer so its output size matches the
    # number of classes in this project.
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
