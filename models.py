"""Segmentation decoders for physically gathered, mean-centered feature maps."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
        nn.GroupNorm(8, outputs),
        nn.GELU(),
    )


class UNet(nn.Module):
    def __init__(self, inputs, classes):
        super().__init__()
        self.stem = block(inputs, 64, kernel=1)
        self.encoder0 = nn.Sequential(block(64, 64), block(64, 64))
        self.down1 = block(64, 128, stride=2)
        self.encoder1 = nn.Sequential(block(128, 128), block(128, 128))
        self.down2 = block(128, 256, stride=2)
        self.bottleneck = nn.Sequential(block(256, 256), block(256, 256))
        self.decoder1 = nn.Sequential(block(384, 128), block(128, 128))
        self.decoder0 = nn.Sequential(block(192, 64), block(64, 64))
        self.output = nn.Conv2d(64, classes, 1)

    def forward(self, x):
        skip0 = self.encoder0(self.stem(x))
        skip1 = self.encoder1(self.down1(skip0))
        x = self.bottleneck(self.down2(skip1))
        x = F.interpolate(x, skip1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder1(torch.cat((x, skip1), dim=1))
        x = F.interpolate(x, skip0.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.decoder0(torch.cat((x, skip0), dim=1)))


class PointwiseMLP(nn.Module):
    def __init__(self, inputs, classes):
        super().__init__()
        layers = []
        for width in (inputs, 400, 400, 400):
            layers.extend([nn.Linear(width, 400), nn.LayerNorm(400), nn.GELU(), nn.Dropout(0.1)])
        self.network = nn.Sequential(*layers, nn.Linear(400, classes))

    def forward(self, x):
        tokens = x.permute(0, 2, 3, 1).contiguous()
        return self.network(tokens).permute(0, 3, 1, 2).contiguous()


def identity_depthwise():
    # Keep the MLP's RNG stream unchanged, including its dropout masks.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layer = nn.Conv2d(400, 400, 3, padding=1, groups=400, bias=False)
        layer.weight.zero_()
        layer.weight[:, 0, 1, 1] = 1
    return layer


class LocalCNN(PointwiseMLP):
    """Add spatial mixing before the second and third hidden projections."""

    def __init__(self, inputs, classes):
        super().__init__(inputs, classes)
        self.spatial_mixers = nn.ModuleDict({
            "hidden2": identity_depthwise(),
            "hidden3": identity_depthwise(),
        })

    def forward(self, x):
        tokens = x.permute(0, 2, 3, 1).contiguous()
        for index, layer in enumerate(self.network):
            if index in (4, 8):
                mixer = self.spatial_mixers["hidden2" if index == 4 else "hidden3"]
                mixed = mixer(tokens.permute(0, 3, 1, 2).contiguous())
                tokens = mixed.permute(0, 2, 3, 1).contiguous()
            tokens = layer(tokens)
        return tokens.permute(0, 3, 1, 2).contiguous()


class QueryDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_norm = nn.LayerNorm(256)
        self.self_attention = nn.MultiheadAttention(256, 8, batch_first=True)
        self.cross_query_norm = nn.LayerNorm(256)
        self.cross_memory_norm = nn.LayerNorm(256)
        self.cross_attention = nn.MultiheadAttention(256, 8, batch_first=True)
        self.ffn_norm = nn.LayerNorm(256)
        self.ffn = nn.Sequential(nn.Linear(256, 2048), nn.GELU(), nn.Linear(2048, 256))

    def forward(self, queries, memory):
        value = self.self_norm(queries)
        queries = queries + self.self_attention(value, value, value, need_weights=False)[0]
        attended, _ = self.cross_attention(
            self.cross_query_norm(queries),
            self.cross_memory_norm(memory),
            self.cross_memory_norm(memory),
            need_weights=False,
        )
        queries = queries + attended
        return queries + self.ffn(self.ffn_norm(queries))


class Transformer(nn.Module):
    """Combine learned query classes and masks into per-pixel log probabilities."""

    def __init__(self, inputs, classes):
        super().__init__()
        self.memory_projection = nn.Conv2d(inputs, 256, 1)
        self.mask_feature_projection = nn.Conv2d(inputs, 256, 1)
        self.learned_queries = nn.Embedding(16, 256)
        self.decoder = nn.ModuleList(QueryDecoderLayer() for _ in range(6))
        self.output_norm = nn.LayerNorm(256)
        self.query_class_head = nn.Linear(256, classes + 1)
        self.query_mask_embedding = nn.Linear(256, 256)

    def forward(self, x):
        memory = self.memory_projection(x).flatten(2).transpose(1, 2).contiguous()
        queries = self.learned_queries.weight.unsqueeze(0).expand(x.size(0), -1, -1)
        for layer in self.decoder:
            queries = layer(queries, memory)
        queries = self.output_norm(queries)
        # The last class denotes an unmatched query.
        classes = self.query_class_head(queries).softmax(-1)[..., :-1]
        masks = torch.einsum("bqd,bdhw->bqhw", self.query_mask_embedding(queries),
                             self.mask_feature_projection(x)).sigmoid()
        scores = torch.einsum("bqc,bqhw->bchw", classes, masks).clamp_min(1e-8)
        return (scores / scores.sum(1, keepdim=True).clamp_min(1e-8)).log()
