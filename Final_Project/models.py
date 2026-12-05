# model iterations

from torch import nn


def conv_block(in_ch, out_ch):
    # two 3x3 convs then maxpool
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SeaCNNv1(nn.Module):
    # 4 conv blocks (32, 64, 128, 256 filters) + global average pooling
    # 128x128 input becomes 8x8x256 before pooling
    img_size = 128
    augment = "basic"
    epochs = 100

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class ResBlock(nn.Module):
    # two 3x3 convs, then the input is added back on before the last relu

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


def res_stage(in_ch, out_ch, stride):
    # first block downsamples, second keeps the size
    return nn.Sequential(ResBlock(in_ch, out_ch, stride), ResBlock(out_ch, out_ch))


class SeaCNNv2(nn.Module):
    # resnet-style: stem + 4 stages of 2 residual blocks (32, 64, 128, 256 filters)
    # 16 conv layers vs 8 in v1
    # 224x224 input -> 112 after the stem -> 112, 56, 28, 14 after each stage
    img_size = 224
    augment = "basic"
    epochs = 100

    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.features = nn.Sequential(
            res_stage(32, 32, stride=1),
            res_stage(32, 64, stride=2),
            res_stage(64, 128, stride=2),
            res_stage(128, 256, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class SeaCNNv3(SeaCNNv2):
    # same network and input size as v2, only stronger augmentation
    # (v2 overfit: 88% train vs 67% val accuracy)
    augment = "strong"


class SeaCNNv4(SeaCNNv3):
    # same as v3 but trained for 200 epochs
    # v3 was still improving when its learning rate reached 0 at epoch 100
    epochs = 200
