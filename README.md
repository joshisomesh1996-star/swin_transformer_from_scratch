# 🌊 Swin Transformer From Scratch (PyTorch)

A **from-scratch implementation of the Swin Transformer** in PyTorch, built step by step **without using `nn.MultiheadAttention`**. This project focuses on understanding the internals of **window-based self-attention**, **shifted windows**, and **relative positional bias**, and applies them to **MNIST classification**.

---

## ✨ Key Highlights

- ✅ Custom **Window-based Multi-Head Self-Attention**
- ✅ **Shifted Window Attention (SW-MSA)** with masking
- ✅ **Relative Position Bias** (paper-faithful)
- ✅ Fully modular and readable PyTorch implementation
- ✅ Trained and evaluated on **MNIST**
- ❌ No black-box attention layers — everything is explicit

---

## 🧠 What This Project Implements

This repository recreates the **core ideas of the Swin Transformer** architecture:

- **Window-based Self-Attention (W-MSA):** Attention is computed within fixed-size windows to reduce computational complexity.
- **Shifted Window Self-Attention (SW-MSA):** Windows are shifted between layers to enable cross-window information flow.
- **Relative Position Bias:** Each attention head learns spatial relationships between tokens inside a window.

---

## 🏗️ Model Architecture (MNIST)

28×28 Image → Patch Embedding (2×2 Conv, stride=2) → 14×14 Tokens → Swin Block (W-MSA) → Swin Block (SW-MSA) → LayerNorm → Global Average Pooling → Linear Classifier (10 classes)

> Only **Stage 1** is used. For MNIST-sized images, deeper hierarchical stages are unnecessary and may introduce invalid window sizes.

---

## 📂 Code Structure

- `window_partition()` — splits feature maps into non-overlapping windows  
- `window_reverse()` — reconstructs feature maps from windows  
- `WindowAttention` — window-based multi-head self-attention with relative position bias  
- `SwinBlock` — W-MSA / SW-MSA + MLP + residual connections  
- `PatchMerging` — implemented but not used in the final MNIST model  
- `TwoStageSwinMNIST` — end-to-end Swin classifier  
- Training loop — MNIST training and evaluation

---

## 📚 References

- Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV 2021  
- Official Swin Transformer GitHub  
- PyTorch Documentation
