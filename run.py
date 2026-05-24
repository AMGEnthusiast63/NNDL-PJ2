import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A, VGG_A_LeakyReLU, VGG_A_Dropout, VGG_A_BatchNorm, VGG_A_Light
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

# add our package dir to path 
module_path = os.path.dirname(os.getcwd())
home_path = module_path
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')

# Make sure you are using the right device.
device_id = device_id
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

print(device)

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))



# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
for X,y in train_loader:
    ## --------------------
    # Add code as needed
    print("Input batch shape:", X.shape)
    print("Label batch shape:", y.shape)

    img = X[0].numpy().transpose(1, 2, 0)
    img = img * 0.5 + 0.5

    print("Sample label:", y[0].item())
    ## --------------------
    break



# This function is used to calculate the accuracy of model classification
def get_accuracy(model, data_loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)

            prediction = model(x)
            prediction = torch.argmax(prediction, dim=1)

            correct += (prediction == y).sum().item()
            total += y.size(0)

    accuracy = correct / total

    return accuracy

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None, outdir=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            # You may need to record some variable values here
            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            ## --------------------
            # Add your code
            loss_list.append(loss.item())

            learning_curve[epoch] += loss.item()

            loss.backward()

            grad.append(
                model.classifier[-1].weight.grad.norm().item()
            ) 
            ## --------------------

            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)
        display.clear_output(wait=True)
        f, axes = plt.subplots(1, 2, figsize=(15, 3))

        learning_curve[epoch] /= batches_n
        axes[0].plot(learning_curve)

        # Test your model and save figure here (not required)
        # remember to use model.eval()
        ## --------------------
        # Add code as needed
        train_acc = get_accuracy(model, train_loader)
        val_acc = get_accuracy(model, val_loader)

        train_accuracy_curve[epoch] = train_acc
        val_accuracy_curve[epoch] = val_acc

        axes[1].plot(train_accuracy_curve, label='train_acc')
        axes[1].plot(val_accuracy_curve, label='val_acc')

        axes[1].legend()

        print(
            f'Epoch [{epoch+1}/{epochs_n}] '
            f'Loss: {learning_curve[epoch]:.4f} '
            f'Train Acc: {train_acc:.4f} '
            f'Val Acc: {val_acc:.4f}'
        )

        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch

            if best_model_path is not None:
                torch.save(model.state_dict(), best_model_path)
                print(f"New best model saved at epoch {epoch+1} with val accuracy {val_acc:.4f}")
        if outdir is not None:
            plt.savefig(os.path.join(outdir, f'training_curve.png'))
        else:
            plt.savefig('training_curve.png')       
        ## --------------------

    return losses_list, grads, max_val_accuracy, max_val_accuracy_epoch


# Train your model
# feel free to modify
epo = 150
save_path = '/data/zhuchenyao/VGG_BatchNorm/results_new/vgg_a_bn_sgd_best'
os.makedirs(save_path, exist_ok=True)
best_model_path = '/data/zhuchenyao/VGG_BatchNorm/ckpts_new/vgg_a_bn_sgd_best.pth'
set_random_seeds(seed_value=2020, device=device)

model = VGG_A_BatchNorm()

# model.load_state_dict(
#     torch.load('/data/zhuchenyao/VGG_BatchNorm/ckpt/vgg_a.pth')
# )

lr = 1e-2
# optimizer = torch.optim.Adam(model.parameters(), lr = lr) # basic
# optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay=1e-4) # with weight decay
# optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9) # with momentum
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4) # with decay and momentum
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epo)

loss, grads, max_val_accuracy, max_val_accuracy_epoch = train(
    model, optimizer, criterion, train_loader, val_loader, scheduler=scheduler, epochs_n=epo, best_model_path=best_model_path, outdir=save_path
    )

np.savetxt(os.path.join(save_path, 'loss.txt'), loss, fmt='%s', delimiter=' ')
np.savetxt(os.path.join(save_path, 'grads.txt'), grads, fmt='%s', delimiter=' ')
np.savetxt(os.path.join(save_path, 'max.txt'), (max_val_accuracy, max_val_accuracy_epoch), fmt='%s', delimiter=' ')

# Maintain two lists: max_curve and min_curve,
# select the maximum value of loss in all models
# on the same step, add it to max_curve, and
# the minimum value to min_curve
min_curve = []
max_curve = []
## --------------------
# Add your code
loss_array = np.array(loss)

for step_losses in loss_array:
    flattened = np.array(step_losses).flatten()

    max_curve.append(np.max(flattened))
    min_curve.append(np.min(flattened))
## --------------------

# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape():
    x = np.arange(len(min_curve))

    plt.figure(figsize=(10, 6))

    plt.plot(x, min_curve, label='Min Loss')
    plt.plot(x, max_curve, label='Max Loss')

    plt.fill_between(
        x,
        min_curve,
        max_curve,
        alpha=0.3
    )

    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.title('Loss Landscape')

    plt.legend()

    plt.grid(True)

    plt.savefig(os.path.join(save_path, 'loss_landscape.png'))

plot_loss_landscape()