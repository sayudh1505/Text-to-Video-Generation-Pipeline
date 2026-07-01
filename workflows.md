# Text-to-Video Generation Pipeline Workflows & Validation

This document details the system design, data transformation flow, and quality validation stages for the Text-to-Video generation pipeline. To ensure high-quality and consistent inputs for the downstream rendering pipeline, we implement a multi-stage data processing and model validation architecture.

---

## System Architecture Overview

```mermaid
graph TD
    A[User Input Prompt] --> B[Stage 1: Input Preprocessing & Validation]
    B --> B1[Token Length Normalization]
    B --> B2[Text Pre-processing / Safety Filter]
    B1 & B2 --> C[Stage 2: Model Inference Pipeline]
    C --> C1[CLIP Text Encoding]
    C1 --> C2[U-Net 3D Temporal Denoising]
    C2 --> C3[VAE Decoding to Pixel Space]
    C3 --> D[Stage 3: Output Rendering & Frame Validation]
    D --> D1[Descriptive Statistics Frame Quality Validation]
    D1 --> D2[OpenCV Temporal Export]
    D2 --> E[Generated Output MP4/GIF]
```

---

## 3-Stage Pipeline Validation Workflow

### Stage 1: Input Preprocessing and Validation
Before passing raw textual inputs to the ModelScope diffusion model, we execute an automated cleaning script to normalize inputs and eliminate syntax anomalies that can degrade visual outputs:
1. **Token Length Normalization**: Truncates or pads the input text to match the 77-token limit of the underlying CLIP text encoder.
2. **Cleaning and Filtering**: Removes non-ASCII anomalies, excessive whitespace, and special characters.
3. **Negative Prompting Injection**: Standardizes output settings by automatically merging optional negative prompts (e.g., `"blurry, low quality, static, text, watermark"`) to prevent typical generation artifacts.

### Stage 2: Model Inference Pipeline (ModelScope 1.7B)
The core generation is performed by a 3D UNet architecture with temporal cross-attention layers, mapping text features into a sequence of video latents:
1. **Text Encoding**: Converts input prompt tokens into 1024-dimensional semantic embedding vectors.
2. **Temporal Latent Denoising**: Starts with a Gaussian noise latent tensor of shape `[1, 4, 16, 32, 32]` (representing 16 frames of `256x256` resolution). Over a default of 25 denoising steps using the `DPMSolverMultistepScheduler`, the latent space is denoised guided by the text embedding.
3. **VAE Decoding**: Decodes the temporal latent tensors into the pixel-space RGB frames (`[16, 3, 256, 256]`).

### Stage 3: Output Rendering & Frame Quality Validation
Post-processing ensures the integrity of the generated output before serving it to client-ready dashboards:
1. **Frame Quality Validation**: Computes descriptive statistics (mean and standard deviation) on pixel intensity tensors for each frame. This automatically catches "dead" frames (solid black, white, or static noise) indicating numerical overflow or GPU memory degradation (e.g., standard deviation close to 0 or out-of-bounds intensity values).
2. **Temporal Frame Stitching**: Uses OpenCV to compile the floating-point pixel frames into standard 8-bit RGB video frames, saving them as an optimized H.264 MP4 file at 8 Frames Per Second (FPS).
