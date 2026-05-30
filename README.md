# Text-Prompted Segmentation for Drywall QA
### A Two-Stage YOLO + SAM Pipeline for Defect Detection

---

## Overview

This project implements a text-conditioned segmentation pipeline for construction quality assurance. It combines **YOLOv8 object detection** with a **fine-tuned Segment Anything Model (SAM)** to detect and segment drywall defects from natural language prompts.

Supported prompts:
- `"segment taping area"` — detects and segments drywall taping/seam regions
- `"crack"` — detects and segments cracks and structural fractures

---

## Results Summary

| Metric | Value |
|---|---|
| YOLO mAP@50 | 87.77% |
| SAM Mean IoU | 42.51% |
| SAM Dice Coefficient | 57.40% |
| Inference Speed | ~60 ms/image (~17 FPS) |
| Total Model Size | 369 MB |

---

## Pipeline Architecture

```
Text Prompt
    │
    ▼
Semantic Keyword Matcher
    │
    ▼
YOLOv8n (Object Detection)  ──→  Bounding Boxes
    │
    ▼
Fine-tuned SAM (Segmentation)  ──→  Binary Mask (PNG)
```

**Stage 1 — Text-to-Detection (YOLO):** YOLOv8n detects bounding boxes for crack and taping area classes via semantic keyword matching.

**Stage 2 — Detection-to-Segmentation (SAM):** Fine-tuned SAM uses YOLO bounding boxes as spatial prompts to generate precise pixel-level masks.

---

## Model Details

### YOLOv8n Detector
- Architecture: YOLOv8 Nano
- Classes: 2 (`crack`, `taping area`)
- Input size: 640×640
- Training: 60 epochs with early stopping (patience=10)
- Parameters: 3.01M | Weights: 11.47 MB

### SAM Segmentation Model
- Backbone: Vision Transformer-B (ViT-B), frozen (89M params)
- Fine-tuned modules: Prompt Encoder + Mask Decoder (4.1M trainable params — only 4.4% of total)
- Input size: 1024×1024
- Training: 15 epochs

---

## Dataset

| Dataset | Prompt | Train | Val | Total |
|---|---|---|---|---|
| Drywall Taping | `segment taping area` | 817 | 205 | 1022 |
| Crack Detection | `crack` | 849 | 211 | 1050 |
| **Combined (YOLO)** | — | **1655** | **414** | **2069** |

---

## Training Configuration

| Parameter | YOLO | SAM |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning Rate | Auto | 1e-5 |
| Batch Size | 16 | 2 |
| Epochs | 60 | 15 |
| LR Scheduler | — | CosineAnnealing |
| Mixed Precision | AMP | AMP (GradScaler) |
| Hardware | NVIDIA L4 | NVIDIA L4 |

### Loss Function (SAM)
Hybrid Dice + Focal + Boundary loss:

```
L_total = 1.0 * L_Dice + 2.0 * L_Focal + 0.5 * L_Boundary
```

---

## Keyword Mapping

| Class | Recognized Prompts |
|---|---|
| `crack` | crack, cracks, fracture, fissure, split, hairline, damage, broken, structural crack, wall crack, line crack |
| `taping area` | tape, taping, seam, joint, drywall seam, tape line, joint compound, mud line, taping area, segment taping area |

---

## Output Format

- Binary PNG masks
- Single-channel, pixel values ∈ {0, 255}

---

## Computational Profile

| Metric | Value |
|---|---|
| YOLO training time | ~12.7 min (60 epochs) |
| SAM training time | ~1.5 hrs (15 epochs) |
| YOLO inference | 1.6 ms/image |
| SAM inference | 58.1 ms/image |
| GPU memory (YOLO) | 2.8 GB |
| GPU memory (SAM) | 6.2 GB |

---

## Known Limitations

- **Error cascading:** YOLO misdetections propagate directly to SAM with no fallback
- **Thin defect detection:** Structures under ~3px may be missed at 1024×1024 SAM resolution
- **Label noise:** Ground truth taping masks generated via statistical methods (CLAHE + ridge + morphology) may not be perfectly precise
- **Domain specificity:** Trained on construction site imagery; generalization not guaranteed

---
