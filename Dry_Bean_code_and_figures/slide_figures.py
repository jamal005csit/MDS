# Larger-font confusion matrix for the slides, drawn from the saved table
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
cm = pd.read_csv("tables/confusion_svm.csv", index_col=0)
cm.index = cm.columns = [c.title() for c in cm.columns]
plt.figure(figsize=(9, 7.4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 15})
plt.xticks(rotation=40, ha="right", fontsize=14); plt.yticks(rotation=0, fontsize=14)
plt.xlabel("Predicted", fontsize=15); plt.ylabel("True", fontsize=15)
plt.tight_layout(); plt.savefig("figures/11_confusion_svm_slide.png", dpi=170)
