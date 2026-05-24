import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Paths to different experiment folders
# ==========================================
experiment_paths = {
    'BN_1e-3': '/data/zhuchenyao/VGG_BatchNorm/results_new/vgg_a_bn_decay_1e-3',
    'BN_2e-3': '/data/zhuchenyao/VGG_BatchNorm/results_new/vgg_a_bn_decay_2e-3',
    'BN_1e-4': '/data/zhuchenyao/VGG_BatchNorm/results_new/vgg_a_bn_decay_1e-4',
    'BN_5e-4': '/data/zhuchenyao/VGG_BatchNorm/results_new/vgg_a_bn_decay_5e-4'
}

# ==========================================
# Plot multiple loss landscapes
# ==========================================
plt.figure(figsize=(12, 8))

for experiment_name, exp_path in experiment_paths.items():

    loss_path = os.path.join(exp_path, 'loss.txt')

    # load saved losses
    loss = np.loadtxt(loss_path, dtype=str)

    # reconstruct nested list
    processed_loss = []

    for row in loss:
        row_losses = [float(x) for x in row]
        processed_loss.append(row_losses)

    min_curve = []
    max_curve = []
    mean_curve = []

    for step_losses in processed_loss:
        flattened = np.array(step_losses).flatten()

        min_curve.append(np.min(flattened))
        max_curve.append(np.max(flattened))
        mean_curve.append(np.mean(flattened))

    x = np.arange(len(min_curve))

    # mean curve
    plt.plot(x, mean_curve, label=f'{experiment_name} Mean')

    # landscape region
    plt.fill_between(
        x,
        min_curve,
        max_curve,
        alpha=0.2
    )

# ==========================================
# Final plot formatting
# ==========================================
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Landscape Comparison')
plt.legend()
plt.grid(True)

save_path = './combined_loss_landscape_BN_LR.png'
plt.savefig(save_path)

print(f'Saved combined plot to: {save_path}')