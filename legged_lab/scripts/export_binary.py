import torch
from struct import pack

MODEL_PATH = 'Exported_policy/exported_policy.pt'
BINARY_PATH = None

model = torch.jit.load(MODEL_PATH, map_location='cpu')

def write_tensor_to_file(f, name, tensor):
    assert len(tensor.shape) <= 3 # 0, 1, 2, 3
    if len(tensor.shape) == 1:
        tensor = tensor.unsqueeze(-1)
    elif len(tensor.shape) == 0:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif len(tensor.shape) == 3: # conv 1d
        tensor = tensor.transpose(1, 2).contiguous().flatten(start_dim=1)
    name_size = pack('<i', len(name))
    f.write(name_size)
    f.write(bytes(name, 'utf-8'))
    f.write(pack('<i', tensor.shape[0]))
    f.write(pack('<i', tensor.shape[1]))
    for d in tensor.flatten():
        f.write(pack('<d', d.item()))

if BINARY_PATH is not None:
    with open(BINARY_PATH, 'wb') as f:
        for k, param in model.named_parameters():
            data = param.cpu().to(torch.float64)
            write_tensor_to_file(f, k, data)

    for k, param in model.named_parameters():
        print(k, param.shape)
else:
    print("No binary path specified.")
