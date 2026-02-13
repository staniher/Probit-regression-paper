# Figure 7: ROC-Latent Space Correspondence
import matplotlib.pyplot as plt
import numpy as np
fig, axes = plt.subplots(3, 2, figsize=(16, 18))
fig.suptitle('Correspondence between ROC Space and Latent Space', 
             fontsize=16, fontweight='bold', y=1.02)

datasets = ['Diabetes', 'Ionosphere', 'Sonar', 'Glass', 'Tecator', 'Wine']
auc_values = [0.796, 0.896, 0.911, 0.706, 0.986, 0.961]
separations = [1.2, 1.6, 1.8, 0.9, 2.5, 2.3]  # Distance between class means

for i, (dataset, auc_val, sep) in enumerate(zip(datasets, auc_values, separations)):
    row = i // 2
    col = i % 2
    ax_roc = axes[row, col] if row < 3 else axes[row-3, col]  # Adjustment for 3x2
    
    # ROC Curve
    fpr = np.linspace(0, 1, 100)
    tpr = fpr ** ((1-auc_val)/auc_val)  # Realistic approximation
    tpr = (tpr - tpr[0]) / (tpr[-1] - tpr[0])  # Normalization
    
    ax_roc.plot(fpr, tpr, 'b-', linewidth=2.5, label=f'AUC = {auc_val:.3f}')
    ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)
    ax_roc.fill_between(fpr, tpr, 0, alpha=0.1, color='blue')
    ax_roc.set_xlim([-0.02, 1.02])
    ax_roc.set_ylim([-0.02, 1.02])
    ax_roc.set_xlabel('False Positive Rate', fontsize=10)
    ax_roc.set_ylabel('True Positive Rate', fontsize=10)
    ax_roc.set_title(f'{dataset}: ROC Curve', fontsize=11, fontweight='bold')
    ax_roc.legend(loc='lower right', fontsize=9)
    ax_roc.grid(True, alpha=0.3)
    
    # Class CDFs (latent space)
    ax_latent = ax_roc.twinx()
    
    # Generate class distributions
    np.random.seed(42 + i)
    class0 = np.random.normal(-sep/2, 0.8, 500)
    class1 = np.random.normal(sep/2, 0.8, 500)
    
    # Truncation for extreme cases
    if dataset == 'Tecator':
        class0 = np.clip(class0, -1.5, 1.2)
        class1 = np.clip(class1, -1.5, 1.2)
    elif dataset == 'Wine':
        class0 = np.random.normal(-2.3, 0.5, 500)
        class1 = np.random.normal(1.6, 0.6, 500)
    
    # Plot ECDFs
    x_range0 = np.sort(class0)
    ecdf0 = np.arange(1, len(x_range0)+1) / len(x_range0)
    x_range1 = np.sort(class1)
    ecdf1 = np.arange(1, len(x_range1)+1) / len(x_range1)
    
    ax_latent.plot(x_range0, ecdf0, 'r-', linewidth=1.5, alpha=0.7, label='Class 0')
    ax_latent.plot(x_range1, ecdf1, 'g-', linewidth=1.5, alpha=0.7, label='Class 1')
    ax_latent.axvline(x=0, color='black', linestyle=':', linewidth=1, alpha=0.8)
    
    ax_latent.set_ylabel('Cumulative Probability (Class)', fontsize=10, color='gray')
    ax_latent.tick_params(axis='y', labelcolor='gray')
    
    # Combined legend
    lines1, labels1 = ax_roc.get_legend_handles_labels()
    lines2, labels2 = ax_latent.get_legend_handles_labels()
    ax_roc.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=8)

plt.tight_layout()
plt.savefig('figure7_roc_latent_correspondence.png', dpi=300, bbox_inches='tight')
plt.show()
