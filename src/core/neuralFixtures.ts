// Small standalone source fixtures. Live official repository verification is in scripts/verify-official-models.ts.
export const resnetFixture = `
class BasicBlock(nn.Module):
    expansion: int = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)
class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        self.inplanes = 4
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 4, layers[0])
        self.layer2 = self._make_layer(block, 8, layers[1], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8 * block.expansion, num_classes)
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride=stride), nn.BatchNorm2d(planes))
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for k in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)
    def _forward_impl(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)
    def forward(self, x):
        return self._forward_impl(x)
def resnet18():
    return _resnet(BasicBlock, [2, 2], None, True)
def resnet34():
    return _resnet(BasicBlock, [3, 4], None, True)
`;
export const transformerFixture = `
class Transformer(Module):
    def __init__(self, d_model=4, nhead=2, num_encoder_layers=3, num_decoder_layers=3, norm_first=False):
        self.d_model = d_model
        self.nhead = nhead
        encoder_layer = TransformerEncoderLayer(d_model, nhead, norm_first=norm_first)
        decoder_layer = TransformerDecoderLayer(d_model, nhead, norm_first=norm_first)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, LayerNorm(d_model))
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, LayerNorm(d_model))
    def forward(self, src, tgt):
        memory = self.encoder(src)
        output = self.decoder(tgt, memory)
        return output
class TransformerEncoder(Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
    def forward(self, src):
        output = src
        for mod in self.layers:
            output = mod(output)
        if self.norm is not None:
            output = self.norm(output)
        return output
class TransformerDecoder(Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
    def forward(self, tgt, memory):
        output = tgt
        for mod in self.layers:
            output = mod(output, memory)
        if self.norm is not None:
            output = self.norm(output)
        return output
class TransformerEncoderLayer(Module):
    def __init__(self, d_model, nhead, norm_first=False):
        self.self_attn = MultiheadAttention(d_model, nhead)
        self.linear1 = Linear(d_model, 8)
        self.linear2 = Linear(8, d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm_first = norm_first
    def _sa_block(self, x):
        return self.self_attn(x, x, x, need_weights=False)[0]
    def _ff_block(self, x):
        return self.linear2(F.relu(self.linear1(x)))
    def forward(self, src):
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x))
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x))
            x = self.norm2(x + self._ff_block(x))
        return x
class TransformerDecoderLayer(Module):
    def __init__(self, d_model, nhead, norm_first=False):
        self.self_attn = MultiheadAttention(d_model, nhead)
        self.multihead_attn = MultiheadAttention(d_model, nhead)
        self.linear1 = Linear(d_model, 8)
        self.linear2 = Linear(8, d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.norm_first = norm_first
    def _sa_block(self, x):
        return self.self_attn(x, x, x, need_weights=False)[0]
    def _mha_block(self, x, mem):
        return self.multihead_attn(x, mem, mem, need_weights=False)[0]
    def _ff_block(self, x):
        return self.linear2(F.relu(self.linear1(x)))
    def forward(self, tgt, memory):
        x = tgt
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x))
            x = x + self._mha_block(self.norm2(x), memory)
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm1(x + self._sa_block(x))
            x = self.norm2(x + self._mha_block(x, memory))
            x = self.norm3(x + self._ff_block(x))
        return x
def _get_clones(module, N):
    return ModuleList([copy.deepcopy(module) for k in range(N)])
`;
