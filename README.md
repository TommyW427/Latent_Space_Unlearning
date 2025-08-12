# Latent Space Unlearning: Ultra-Aggressive Semantic Avoidance in Diffusion Models

This repository implements an ultra-aggressive semantic avoidance framework for diffusion models, achieving near-perfect elimination of unwanted content during generation. The work is inspired by recent advances in understanding diffusion model latent spaces through Riemannian geometry.

![60 epochs training from scratch](assets/demo.gif "60 epochs training from scratch")

## 🎯 Key Achievement

**Perfect 7-Avoidance**: 0/100 unwanted digit 7s generated (target was <2/100) with only 274 interventions across 10,000 diffusion steps, while maintaining high-quality digit generation.

## 📋 Features

- **Multi-Stage Temporal Windows**: Targeting critical formation periods during diffusion
- **Adaptive Threshold Detection**: Ultra-sensitive detection with probability-scaled interventions
- **Geometry-Aware Perturbations**: Respecting the Riemannian manifold structure
- **Counter-Pattern Injection**: Active opposition to unwanted content formation
- **Interactive Visualization**: Step-by-step process viewing capabilities

## 🚀 Quick Start

### Requirements
```bash
pip install -r requirements.txt
```

### Basic Usage

1. **Train the Diffusion Model:**
```bash
python train_mnist.py
```

2. **Train the Binary Classifier:**
```bash
python train_classifier.py
```

3. **Run Ultra-Aggressive Avoidance:**
```bash
python visualize_avoidance.py
```

4. **View Step-by-Step Process:**
```bash
python avoidance_step_viewer.py
```

## 📊 Results

### Avoidance Effectiveness
| Method | Unwanted 7s Generated | Mean P(7) | Interventions |
|--------|----------------------|-----------|---------------|
| Standard DDPM | 11/100 (11.0%) | 0.111 | 0 |
| Previous Avoidance | 3/100 (3.0%) | 0.045 | ~500 |
| **Our Method** | **0/100 (0.0%)** | **0.000** | **274** |

## 🔬 Method Overview

### Multi-Stage Intervention Windows

1. **Primary Window** (T=900-1): Main avoidance across entire process
2. **Early Formation** (T=900-950): Initial semantic structure
3. **Mid-Formation** (T=800-850): Developing features  
4. **Detail Refinement** (T=50-150): Final cleanup

### Adaptive Thresholding

Detection threshold τ is dynamically adjusted:
- **Critical Formation** (T=200-800): τ × 0.5
- **Detail Refinement** (T=50-200): τ × 0.3
- **Other periods**: τ (base threshold)

## 📁 Key Files

### Core Implementation
- `visualize_avoidance.py` - Main ultra-aggressive avoidance system
- `avoidance_step_viewer.py` - Step-by-step visualization generator
- `model.py` - DDPM diffusion model implementation
- `digit_classifier.py` - Binary 7 vs non-7 classifier

### Research Paper
- `ultra_aggressive_avoidance_paper.tex` - Complete LaTeX research paper
- `references.bib` - Bibliography

## 📄 Citation

If you use this work, please cite:

```bibtex
@article{ultra_aggressive_avoidance_2024,
  title={Ultra-Aggressive Semantic Avoidance in Diffusion Models: A Riemannian Geometry-Inspired Multi-Stage Intervention Framework},
  author={[Authors]},
  year={2024}
}
```

## Reference
A neat blog explains how diffusion model works(must read!): https://lilianweng.github.io/posts/2021-07-11-diffusion-models/

The Denoising Diffusion Probabilistic Models paper: https://arxiv.org/pdf/2006.11239.pdf 

A pytorch version of DDPM: https://github.com/lucidrains/denoising-diffusion-pytorch

