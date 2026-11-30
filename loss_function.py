import os
import numpy as np
import matplotlib.pyplot as plt

# Theoretical cross-entropy loss
p = np.linspace(0.001, 1.0, 1000)
loss = -np.log(p)

plt.figure(figsize=(10, 6))
plt.plot(p, loss, linewidth=2.5, label=r'$L = -\ln(p_{\mathrm{correct}})$')

plt.title("Cross-Entropy Loss Function", fontsize=16, pad=15)
plt.xlabel("Probability assigned to the correct class", fontsize=12)
plt.ylabel("Loss", fontsize=12)

plt.xlim(0, 1)
plt.ylim(0, 7)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)

plt.annotate(
    "High loss\n(low confidence)",
    xy=(0.1, -np.log(0.1)),
    xytext=(0.22, 5.5),
    arrowprops=dict(arrowstyle="->"),
    fontsize=10
)

plt.annotate(
    "Low loss\n(high confidence)",
    xy=(0.9, -np.log(0.9)),
    xytext=(0.58, 1.5),
    arrowprops=dict(arrowstyle="->"),
    fontsize=10
)

plt.tight_layout()

os.makedirs("report/images", exist_ok=True)
output = "report/images/loss_function.png"
plt.savefig(output, dpi=240, bbox_inches="tight")
plt.close()

print(f"Image created: {os.path.abspath(output)}")
print("This is a theoretical illustration, not experimental model data.")
