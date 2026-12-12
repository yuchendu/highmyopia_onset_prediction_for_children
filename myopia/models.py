import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights, convnext_tiny, ConvNeXt_Tiny_Weights, densenet121, DenseNet121_Weights

REGISTRY = {
    'resnet50': (512, 32), 'densenet121': (512, 32), 'convnext_tiny': (512, 32),
    'dinov2': (224, 14), 'dinov3': (256, 16), 'retfound_mae': (224, 16),
    'metadata_mlp': (224, 1),
}
MEAN = [0.485,0.456,0.406]
STD = [0.229,0.224,0.225]
LEGACY_MEAN = [0.4358,0.2185,0.0423]
LEGACY_STD = [0.1972,0.1054,0.0435]


def load_encoder_weights(model, path, skip_prefix=()):
    """Strictly match every encoder tensor; discard only known non-encoder heads."""
    obj = torch.load(path, map_location='cpu', weights_only=True)
    for k in ('model', 'state_dict', 'model_state_dict'):
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]; break
    expected = model.state_dict()
    state = {}
    # Preserve native keys such as DenseNet features.*. Strip wrapper prefixes
    # only when doing so yields an expected encoder key with matching shape.
    for key,value in obj.items():
        if not isinstance(value, torch.Tensor):
            continue
        variants = [key]
        k = key
        while True:
            prefix = next((p for p in ('module.', 'features.', 'backbone.', 'encoder.') if k.startswith(p)), None)
            if prefix is None: break
            k = k[len(prefix):]
            variants.append(k)
        for k in variants:
            if k in expected and expected[k].shape == value.shape:
                if k in state: raise RuntimeError(f'Duplicate weight mapping: {k}')
                state[k] = value
                break
    missing = [k for k in expected if k not in state]
    if missing:
        raise RuntimeError(f'Incompatible checkpoint: {len(missing)} missing/mismatched encoder tensors: {missing[:12]}')
    model.load_state_dict(state, strict=True)
    return len(expected)


def build_encoder(name, size, init='random', weights=None):
    if name == 'resnet50':
        net = resnet50(weights=ResNet50_Weights.DEFAULT if init=='imagenet' else None)
        net.fc = nn.Identity()
        if init=='local': load_encoder_weights(net, weights, ('fc.','head_projection.'))
        return net, 2048
    if name == 'densenet121':
        net = densenet121(weights=DenseNet121_Weights.DEFAULT if init=='imagenet' else None)
        net.classifier = nn.Identity()
        if init=='local': load_encoder_weights(net, weights, ('classifier.',))
        return net, 1024
    if name == 'convnext_tiny':
        net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if init=='imagenet' else None)
        net.classifier[2] = nn.Identity()
        if init=='local': load_encoder_weights(net, weights, ('classifier.2.',))
        return net, 768
    import timm
    if name == 'retfound_mae':
        if init not in ('local','random'):
            raise ValueError('RETFound requires an official local CFP checkpoint')
        if size != 224:
            raise ValueError('RETFound MAE adapter expects 224x224 official checkpoint')
        # MAE pretraining encoder has norm (CLS pooling). Decoder and mask token are discarded.
        net = timm.create_model('vit_large_patch16_224', pretrained=False, num_classes=0,
                                global_pool='token', img_size=size)
        if init=='local': load_encoder_weights(net, weights, ('decoder_', 'mask_token', 'head.', 'fc_norm.'))
        return net, 1024
    if name in ('dinov2','dinov3'):
        arch = {'dinov2':'vit_base_patch14_dinov2.lvd142m', 'dinov3':'vit_base_patch16_dinov3.lvd1689m'}[name]
        net = timm.create_model(arch, pretrained=init=='foundation', num_classes=0, img_size=size)
        if init=='local': load_encoder_weights(net, weights, ('head.',))
        return net, net.num_features
    raise ValueError(f'Unknown backbone {name}')


class RiskModel(nn.Module):
    def __init__(self, name, mode, size, meta_dim, init='random', weights=None, freeze=False):
        super().__init__()
        self.mode, self.freeze = mode, freeze
        self.encoder = None
        dim = 0
        if mode != 'metadata':
            self.encoder, dim = build_encoder(name, size, init, weights)
            if freeze: self.encoder.requires_grad_(False)
        if mode != 'fundus':
            self.meta = nn.Sequential(nn.Linear(meta_dim,32), nn.GELU(), nn.Linear(32,32), nn.GELU())
            dim += 32
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(.2), nn.Linear(dim,3))
        with torch.no_grad():
            self.head[-1].bias[0] = -3.0
            self.head[-1].bias[1:] = -1.5

    def train(self, mode=True):
        super().train(mode)
        if self.freeze and self.encoder is not None:
            self.encoder.eval()
        return self

    def forward(self, x, m):
        parts = []
        if self.encoder is not None:
            if self.freeze:
                with torch.no_grad(): parts.append(self.encoder(x))
            else: parts.append(self.encoder(x))
        if self.mode != 'fundus': parts.append(self.meta(m))
        raw = self.head(torch.cat(parts, dim=1)).float()
        initial = raw[:, :1]
        increments = torch.nn.functional.softplus(raw[:, 1:])
        return torch.cat((initial, initial + increments.cumsum(dim=1)), dim=1)
