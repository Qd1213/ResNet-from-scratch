import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets
from torchvision import transforms
from torch.utils.data.sampler import SubsetRandomSampler

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1, downsample = None): # downsample is a function
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride = stride, padding=1),
                                   nn.BatchNorm2d(out_channels),
                                   nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                                   nn.BatchNorm2d(out_channels))
        self.downsample = downsample 
        self.relu = nn.ReLU()
        self.out_channels = out_channels
        
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample != None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)
    
class ResNet34(nn.Module):
    def __init__ (self, num_classes = 10):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 64, kernel_size=3, stride = 2, padding = 3),
                              nn.BatchNorm2d(64),
                              nn.ReLU())
                              #nn.MaxPool2d(kernel_size=3, stride=2, padding=1),)
        self.layer0 = self.make_layers(3, 64, 64, first_stride=1)
        self.layer1 = self.make_layers(4, 64, 128)
        self.layer2 = self.make_layers(6, 128, 256)
        self.layer3 = self.make_layers(3, 256, 512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
        
    def make_layers(self, blocks, previous_filters, filters, first_stride = 2):
        downsample = None
        if first_stride != 1 or previous_filters != filters:
            downsample = nn.Conv2d(previous_filters, filters, kernel_size = 1, stride = first_stride)
        layers = []
        layers.append(ResidualBlock(previous_filters, filters, stride = first_stride, downsample=downsample))
        for i in range(1, blocks):
            layers.append(ResidualBlock(filters, filters))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x