import os
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch.multiprocessing as mp
import random
import tempfile
import time
import matplotlib.pyplot as plt  


# convolution implementation using matmul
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

# LeNet-5 model
class LeNet5Custom(nn.Module):
    def __init__(self):
        super(LeNet5Custom, self).__init__()
        # convolution C1: 32x32 -> 28x28
        self.conv1 = MyConv2d(1, 6, kernel_size=5, padding=0)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14
        # convolution C3: 14x14 -> 10x10
        self.conv2 = MyConv2d(6, 16, kernel_size=5, padding=0)
        # convolution C5: 10x10 -> 1x1 
        self.conv3 = MyConv2d(16, 120, kernel_size=5, padding=0)
        # Fully connected- input dimension is 120
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = torch.tanh(self.conv1(x)) #tanh activation
        x = self.pool(x)
        x = torch.tanh(self.conv2(x))
        x = self.pool(x)
        x = torch.tanh(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)  # no activation for final layer
        return x

# manual all-reduce sync function
def manual_all_reduce(model, rank, world_size):
    """
    Manually implement All-Reduce using a centralized approach.
    Rank 0 collects gr
    
    ients from all ranks, computes the average, and broadcasts it back.
    """
    for name, param in model.named_parameters():
        if param.grad is None:
            continue  # skip if no grad

        local_grad = param.grad.data.clone() 

        if rank == 0:
            # Rank 0 collects gradients from all other ranks
            sum_grad = local_grad.clone()
            for src in range(1, world_size):
                recv_tensor = torch.zeros_like(local_grad)
                dist.recv(recv_tensor, src=src)  # receive gradient from ranks
                sum_grad += recv_tensor  # accumulate gradients
            
            # compute the average of gradients
            avg_grad = sum_grad / world_size

            # broadcast the averaged gradient back to all ranks
            for dst in range(1, world_size):
                dist.send(avg_grad, dst=dst)
            
            # update rank 0's gradient
            param.grad.data.copy_(avg_grad)

        else:
            # send local gradient to rank 0
            dist.send(local_grad, dst=0)
            
            # receive the averaged gradient from rank 0
            avg_grad = torch.zeros_like(local_grad)
            dist.recv(avg_grad, src=0)

            # update local gradient with the averaged gradient
            param.grad.data.copy_(avg_grad)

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


# main worker func for distributed training
def main_worker(rank, world_size, backend,init_file):
    init_method = f"file:///{init_file.replace(os.sep, '/')}"
    dist.init_process_group(backend=backend, init_method=init_method,
                            rank=rank, world_size=world_size)
    
    
    device = torch.device("cpu")
    
    model = LeNet5Custom().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.0068, momentum=0.9)

    loss_fn = nn.CrossEntropyLoss()
    
    transform = transforms.Compose([
        transforms.Pad(2),  # 28x28 -> 32x32.
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    full_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    # randomly select 100 iindexes from the full training set
    total_indices = list(range(len(full_dataset)))
    random_indices = random.sample(total_indices, 100)
    subset = Subset(full_dataset, random_indices)
    
    # use local subset
    partition_size = 100 // world_size  # 25 examples per process.
    local_indices = list(range(rank * partition_size, (rank + 1) * partition_size))
    local_subset = Subset(subset, local_indices)
    loader = DataLoader(local_subset, batch_size=partition_size, shuffle=True)
    
    num_epochs = 100
    epoch_losses = []
    epoch_accuracies = []
    start_train_time = time.time()  
    for epoch in range(num_epochs):
        model.train()
        batch_loss = 0.0
        batch_count = 0

        optimizer.zero_grad()  # zero gradients at start of epoch

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()  #compute gradients

            batch_loss += loss.item()
            batch_count += 1

        #synchronize gradients after accumulating them across batches
            manual_all_reduce(model, rank, world_size)

            optimizer.step()  # apply optimizer update once per epoch

        avg_loss = batch_loss / batch_count
        epoch_losses.append(avg_loss)
        # evaluate training accuracy on the local training set
        local_acc = compute_local_accuracy(model, local_subset, device)
        epoch_accuracies.append(local_acc)
        if rank == 0:
            print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.4f}, Local Training Accuracy = {local_acc*100:.2f}%")
    end_train_time = time.time()  
    training_time = end_train_time - start_train_time

    # gather losses and accuracies for plotting.
    epoch_losses_tensor = torch.tensor(epoch_losses, dtype=torch.float32)
    epoch_accuracies_tensor = torch.tensor(epoch_accuracies, dtype=torch.float32)
    if rank == 0:
        gathered_losses = [torch.zeros_like(epoch_losses_tensor) for _ in range(world_size)]
        gathered_acc = [torch.zeros_like(epoch_accuracies_tensor) for _ in range(world_size)]
        dist.gather(epoch_losses_tensor, gather_list=gathered_losses, dst=0)
        dist.gather(epoch_accuracies_tensor, gather_list=gathered_acc, dst=0)
        total_program_time = time.time() - start_train_time  
        print(f"Training completed in {training_time:.2f} seconds.")
        print(f"Total program time: {total_program_time:.2f} seconds.")
        plt.figure()
        colors = ['r', 'g', 'b', 'k']
        for i in range(world_size):
            plt.plot(range(1, num_epochs+1), gathered_losses[i].cpu().numpy(),
                     color=colors[i % len(colors)], label=f"Rank {i} Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss per Epoch")
        plt.legend()
        plt.figure()
        for i in range(world_size):
            plt.plot(range(1, num_epochs+1), gathered_acc[i].cpu().numpy()*100,
                     color=colors[i % len(colors)], label=f"Rank {i} Accuracy (%)")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("Local Training Accuracy per Epoch")
        plt.legend()
        plt.show()
    else:
        dist.gather(epoch_losses_tensor, dst=0)
        dist.gather(epoch_accuracies_tensor, dst=0)
    
    dist.barrier()
    dist.destroy_process_group()


# main func using mp.spawn to launch processes
def main():
    start_total = time.time() 
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.close()
    init_file = temp_file.name
    world_size = 4
    backend = "gloo"
    mp.spawn(main_worker, args=(world_size, backend,init_file), nprocs=world_size, join=True)
    end_total = time.time()  
    total_program_time = end_total - start_total
    print(f"Overall program time: {total_program_time:.2f} seconds.")

if __name__ == '__main__':
    main()
