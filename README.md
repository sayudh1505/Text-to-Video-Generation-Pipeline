# Text to Video Generation Pipeline

A complete, production-grade text-to-video generation pipeline utilizing **ModelScope (text-to-video-ms-1.7b)** and Hugging Face **Diffusers**. Designed to run seamlessly on local workstations (with CUDA acceleration) and Google Colab environments.

This pipeline includes a reusable Python package, a Command-Line Interface (CLI) for batch processing, a premium web dashboard built with Gradio, and full technical documentation of processing workflows.

---

## 📁 Repository Structure

```text
├── pipeline/
│   ├── __init__.py          # Exports generator package
│   └── generator.py         # Core TextToVideoGenerator class & optimizations
├── generate.py              # CLI entry point for terminal-based generation
├── app.py                   # Premium Gradio Web UI dashboard
├── Text to Video Generation Pipeline.ipynb   # Colab-ready interactive notebook
├── requirements.txt         # Package dependencies
├── workflows.md             # Detailed 3-stage validation documentation
└── README.md                # This file
```

---

## ⚡ Setup & Installation

### Prerequisite
This pipeline requires a GPU with CUDA support for acceptable inference speeds. You can also run it in the cloud using **Google Colab** (T4 GPU runtime or higher).

### 1. Local Environment Setup
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

*Note: For Windows users without a pre-configured CUDA toolkit, we recommend installing PyTorch with CUDA explicitly first:*
```bash
pip install torch --extra-index-url https://download.pytorch.org/whl/cu118
```

---

## 🚀 How to Run

### Option 1: Command-Line Interface (CLI)
Generate video outputs directly from your terminal:
```bash
python generate.py --prompt "A majestic spaceship sailing through a colorful nebula, sci-fi" --steps 25 --output outputs/nebula.mp4
```

#### CLI Parameters:
* `--prompt`, `-p`: Description of the video (Required)
* `--output`, `-o`: File path to save output (Default: `outputs/generation.mp4`)
* `--steps`, `-s`: Scheduler steps (Default: `25`)
* `--frames`, `-f`: Number of frames to generate (Default: `16`)
* `--guidance-scale`, `-g`: Classifier guidance multiplier (Default: `9.0`)
* `--seed`: Reproducible seed integer (Default: random)
* `--no-optimize`: Disables GPU VRAM memory optimizations
* `--cpu`: Forces generation on CPU (extremely slow)

---

### Option 2: Gradio Web UI Dashboard
Launch an interactive, visually stunning dark-themed dashboard to generate and play videos:
```bash
python app.py
```
After launching, open your browser and navigate to `http://127.0.0.1:7860`.

---

### Option 3: Google Colab
1. Upload this project folder to your Google Drive or commit it to GitHub.
2. Open the file `Text to Video Generation Pipeline.ipynb` in **Google Colab**.
3. Select a **GPU runtime** (Runtime -> Change runtime type -> T4 GPU).
4. Run all cells to install dependencies, run code inline, and generate a public Gradio sharing link.

---

## 🔧 Memory Optimizations
To run on consumer GPUs with lower VRAM (e.g., 4GB–8GB), the generator implements standard Diffusers optimizations by default:
* **FP16 Half-Precision**: Cuts memory usage in half compared to FP32.
* **Model CPU Offloading**: Dynamically copies model sub-modules to the GPU only when active during denoising.
* **VAE Slicing**: Splits the Variational Autoencoder decoding process into chunks to prevent memory spikes.
