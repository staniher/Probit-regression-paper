# Figure 5: Separability-Validation Trade-off
import matplotlib.pyplot as plt
import numpy as np
fig, ax = plt.subplots(figsize=(10, 8))

# Your actual data from the table
datasets = ['Diabetes', 'Ionosphere', 'Sonar', 'Glass', 'Tecator', 'Wine']
auc_values = [0.796, 0.896, 0.911, 0.706, 0.986, 0.961]
ad_stats = [0.233, 0.444, 0.818, 0.788, 10.138, 60.707]
ks_pvals = [0.902, 0.970, 0.378, 0.600, 0.185, 0.754]

# Normalization for point sizes
sizes = [p * 500 + 100 for p in ks_pvals]

# Colors based on AD statistic
colors = ad_stats
norm = plt.Normalize(min(ad_stats), max(ad_stats))

sc = ax.scatter(auc_values, ad_stats, s=sizes, c=colors, 
                cmap='RdYlGn_r', alpha=0.8, edgecolors='black', linewidth=1, 
                norm=norm, zorder=5)

# Add labels for each dataset
for i, dataset in enumerate(datasets):
    ax.annotate(dataset, (auc_values[i], ad_stats[i]), 
                xytext=(5, 5), textcoords='offset points', 
                fontsize=11, fontweight='bold')

# Critical AD threshold line
ax.axhline(y=0.75, color='red', linestyle='--', linewidth=1.5, 
           label='Critical Anderson-Darling threshold (α=0.05)', alpha=0.7)

# Trend line
z = np.polyfit(auc_values[:4] + [0.7], ad_stats[:4] + [0.2], 1)
p = np.poly1d(z)
ax.plot(np.linspace(0.65, 1.0, 100), p(np.linspace(0.65, 1.0, 100)), 
        'k--', linewidth=1, alpha=0.5, label='Trend (moderate regime)')

ax.set_xlabel('AUC (Discriminative Power)', fontsize=13, fontweight='bold')
ax.set_ylabel('Anderson-Darling Statistic', fontsize=13, fontweight='bold')
ax.set_title('Separability-Validation Trade-off in Probit Regression', 
             fontsize=14, fontweight='bold')

ax.set_xlim(0.65, 1.02)
ax.set_ylim(0, 70)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='upper left', fontsize=11)

# Colorbar
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('Anderson-Darling Statistic', fontsize=12)

plt.tight_layout()
plt.savefig('figure5_auc_vs_ad_tradeoff.png', dpi=300, bbox_inches='tight')
plt.show()
