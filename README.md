# Protocol-Aware Federated Coronary Artery Segmentation

> **Work in progress:** This repository contains an ongoing research project. The current work focuses on dataset preparation, annotation comparison, and learning interpretable transformations between annotation protocols. Federated experiments will follow.

## Project goal

Medical institutions may annotate the same anatomy differently. Standard federated learning can treat these annotation differences as if they were genuine anatomical differences.

This project investigates whether simple, interpretable transformations can model hospital-specific annotation protocols before or during federated segmentation training.

The experiments use paired coronary artery annotations from:

- **ImageCAS:** binary coronary artery masks
- **ImageCAS-X:** detailed 14-class coronary artery masks

## Current progress

- Downloaded and organised both datasets on the FAU HPC system
- Identified **800 paired CT cases** shared by ImageCAS and ImageCAS-X
- Stored the paired paths in `splits/paired_cases.csv`
- Created a fixed split:
  - 560 training cases
  - 80 validation cases
  - 160 locked test cases
- Verified matching image shapes and spatial coordinates for the training pairs
- Converted ImageCAS-X masks from 14 classes to binary artery masks
- Calculated baseline Dice overlap against the corresponding ImageCAS masks
- Generated visual overlays for low-, typical-, and high-overlap cases

The inspected baseline examples produced Dice scores of approximately **0.32–0.57**, showing substantial disagreement between the two annotation sets. The exact sources of these differences are still being investigated.

## Current research stage

The next stage is to learn an interpretable transformation from the ImageCAS-X annotation protocol to the ImageCAS protocol using:

1. **Boundary adjustment**  
   A learned offset controls whether the predicted artery boundary expands or contracts.

2. **Vessel extent adjustment**  
   A learned diameter threshold controls how much of the thin or distal vessel structure is retained.

If this model reaches at least **0.70 validation Dice**, it will be used as the main protocol-transformation approach. Otherwise, a small residual network will be investigated.

## Planned work

- Analyse the complete baseline Dice distribution
- Inspect disagreement patterns across paired cases
- Implement boundary and vessel-extent transformations
- Train and validate the protocol transformation model
- Compare against direct segmentation and FedAvg baselines
- Simulate different hospitals using the two annotation protocols
- Evaluate protocol-aware federated training on the locked test set

## Project structure

```text
fedLen/
├── raw/
│   ├── imagecas/
│   └── imagecas_x/
├── scripts/
├── splits/
│   └── paired_cases.csv
├── results/
│   ├── baseline_train_dice.csv
│   └── baseline_training_overlays.png
└── README.md
