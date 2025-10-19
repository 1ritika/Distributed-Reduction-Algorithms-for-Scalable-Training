import os
import math
import random
import time
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch.distributed as dist
import torch.multiprocessing as mp
import matplotlib.pyplot as plt


# conv function using matmul
def my_conv2d(input, weight, bias=None, stride=1, padding=0):
    if padding > 0:
        input = F.pad(input, (padding, padding, padding, padding))

    N, C, H, W = input.shape
    out_channels, _, kH, kW = weight.shape
    out_h = (H - kH) // stride + 1
    out_w = (W - kW) // stride + 1

    input_unf = input.unfold(2, kH, stride).unfold(3, kW, stride)
    input_unf = input_unf.contiguous().view(N, C, out_h, out_w, kH * kW)
    input_unf = input_unf.permute(0, 2, 3, 1, 4).reshape(N, out_h*out_w, C * kH * kW)

    weight_flat = weight.view(out_channels, -1)
    output = torch.matmul(input_unf, weight_flat.t())  

    if bias is not None:
        output += bias.view(1, 1, out_channels)

    output = output.view(N, out_h, out_w, out_channels).permute(0, 3, 1, 2)  
    
    return output


class MyConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(MyConv2d, self).__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x):
        return my_conv2d(x, self.weight, self.bias, self.stride, self.padding)


# lenet5 implementation using the custom conv
class LeNet5Custom(nn.Module):
    def __init__(self):
        super(LeNet5Custom, self).__init__()
        # first conv layer image 32x32 -> 28x28
        self.conv1 = MyConv2d(1, 6, kernel_size=5, padding=0)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14
        # second conv laye 14x14 -> 10x10
        self.conv2 = MyConv2d(6, 16, kernel_size=5, padding=0)
        # third conv layer 10x10 -> 1x1
        self.conv3 = MyConv2d(16, 120, kernel_size=5, padding=0)
        # fully connected layer
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = torch.tanh(self.conv1(x))  
        x = self.pool(x)
        x = torch.tanh(self.conv2(x))
        x = self.pool(x)
        x = torch.tanh(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)  
        return x


# ring allreduce- each process sends to right and receives from left
def ring_all_reduce(tensor, rank, world_size):
    transmit_buffer = tensor.clone()
    received_buffer = torch.zeros_like(tensor)
    # 3 rounds for 4 processes
    for _ in range(world_size - 1):
        transmit_rank = (rank + 1) % world_size
        receive_rank = (rank - 1 + world_size) % world_size
        send_req = dist.isend(transmit_buffer, dst=transmit_rank)
        recv_req = dist.irecv(received_buffer, src=receive_rank)
        send_req.wait()
        recv_req.wait()
        tensor.add_(received_buffer)
        transmit_buffer.copy_(received_buffer)
    tensor.div_(world_size)


# calculates accuracy
def compute_local_accuracy(model, dataset, device):
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        correct = (preds == labels).sum().item()
    return correct / len(labels)


# main training process for each worker
def main_worker(rank, world_size, backend, init_file):
    init_method = f"file:///{init_file.replace(os.sep, '/')}"
    dist.init_process_group(backend=backend, init_method=init_method,
                            rank=rank, world_size=world_size)
    
    device = torch.device("cpu")
    
    model = LeNet5Custom().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.0068, momentum=0.9, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    
    transform = transforms.Compose([
        transforms.Pad(2),  
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    full_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    
    # pick 100 random samples from dataset
    total_indices = list(range(len(full_dataset)))
    random_indices = random.sample(total_indices, 100)
    subset = Subset(full_dataset, random_indices)
    
    # divide among 4 processes
    partition_size = 100 // world_size
    local_indices = list(range(rank * partition_size, (rank + 1) * partition_size))
    local_subset = Subset(subset, local_indices)
    dataloader = DataLoader(local_subset, batch_size=partition_size, shuffle=True)
    
    num_epochs = 100
    epoch_losses = []
    epoch_accuracies = []
    
    # start timing training
    train_start = time.time()
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            
            for param in model.parameters():
                if param.grad is not None:
                    ring_all_reduce(param.grad.data, rank, world_size)
            
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            total_correct += (predicted == labels).sum().item()
              
        avg_loss = total_loss  
        accuracy = 100 * total_correct / total_samples
        epoch_losses.append(avg_loss)
        epoch_accuracies.append(accuracy)
        if rank == 0:
            print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")
    train_end = time.time()
    training_time = train_end - train_start
    
    # gather stats for plotting
    epoch_losses_tensor = torch.tensor(epoch_losses, dtype=torch.float32)
    epoch_accuracies_tensor = torch.tensor(epoch_accuracies, dtype=torch.float32)
    
    if rank == 0:
        gathered_losses = [torch.zeros_like(epoch_losses_tensor) for _ in range(world_size)]
        gathered_accuracies = [torch.zeros_like(epoch_accuracies_tensor) for _ in range(world_size)]
        dist.gather(epoch_losses_tensor, gather_list=gathered_losses, dst=0)
        dist.gather(epoch_accuracies_tensor, gather_list=gathered_accuracies, dst=0)
        
        print(f"Training completed (per process) in {training_time:.2f} seconds")
    else:
        dist.gather(epoch_losses_tensor, dst=0)
        dist.gather(epoch_accuracies_tensor, dst=0)
    
    dist.barrier()
    dist.destroy_process_group()


def main():
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.close()
    init_file = temp_file.name
    
    start_total = time.time()  
    world_size = 4
    backend = "gloo"
    mp.spawn(main_worker, args=(world_size, backend, init_file), nprocs=world_size, join=True)
    end_total = time.time()
    print(f"Overall total program time: {end_total - start_total:.2f} seconds")

if __name__ == '__main__':
    main()
