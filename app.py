import os
import gradio as gr
import time
import sys

# Ensure parent directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Global generator instance for lazy loading
generator_instance = None

def generate_video_fn(
    prompt,
    negative_prompt,
    steps,
    frames,
    guidance_scale,
    fps,
    seed,
    optimize_memory,
    force_cpu,
    progress=gr.Progress(track_tqdm=True)
):
    global generator_instance
    
    if not prompt or prompt.strip() == "":
        return None, "Error: Prompt cannot be empty."
        
    start_time = time.time()
    device_name = "cpu" if force_cpu else "cuda"
    
    # 1. Initialize generator if not already initialized or configuration changed
    progress(0.1, desc="Initializing video generation model...")
    try:
        from pipeline.generator import TextToVideoGenerator
        
        # Determine if we need to reload or create a new generator
        should_reload = (
            generator_instance is None or
            generator_instance.device != ("cpu" if force_cpu else "cuda")
        )
        
        if should_reload:
            generator_instance = TextToVideoGenerator(
                device="cpu" if force_cpu else None,
                use_float16=not force_cpu
            )
            generator_instance.load_pipeline(optimize_memory=optimize_memory)
            
    except Exception as e:
        return None, f"Failed to load model: {str(e)}"

    # 2. Run Generation
    progress(0.3, desc=f"Denoising {frames} frames (using {device_name})...")
    try:
        # If seed is empty/None in Gradio it might be a float or empty
        clean_seed = None if seed == -1 or seed is None else int(seed)
        
        frames_out = generator_instance.generate(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_inference_steps=int(steps),
            num_frames=int(frames),
            guidance_scale=float(guidance_scale),
            seed=clean_seed
        )
    except Exception as e:
        return None, f"Generation failed: {str(e)}"

    # 3. Export to Video
    progress(0.8, desc="Stitching frames into high-quality MP4...")
    try:
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        timestamp = int(time.time())
        output_path = os.path.join(output_dir, f"generated_{timestamp}.mp4")
        
        saved_video = generator_instance.save_video(
            frames=frames_out,
            output_path=output_path,
            fps=int(fps)
        )
        
        elapsed = time.time() - start_time
        status_msg = f"Generated successfully in {elapsed:.1f}s on {device_name.upper()}!"
        progress(1.0, desc="Done!")
        return saved_video, status_msg
        
    except Exception as e:
        return None, f"Failed to save video file: {str(e)}"

# Custom premium CSS
custom_css = """
body {
    background-color: #0b0b10 !important;
}
.gradio-container {
    font-family: 'Outfit', 'Inter', -apple-system, sans-serif !important;
}
.header-box {
    text-align: center;
    padding: 35px 20px;
    background: linear-gradient(135deg, #1b1b2f 0%, #0d0d15 100%);
    border-radius: 16px;
    border: 1px solid rgba(135, 92, 255, 0.25);
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
}
.header-title {
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(45deg, #ff007f, #8b5cf6, #00f0ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
    letter-spacing: -1px;
}
.header-subtitle {
    color: #94a3b8;
    font-size: 1.1rem;
    font-weight: 400;
}
.generate-btn {
    background: linear-gradient(90deg, #ff007f 0%, #8b5cf6 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    padding: 12px 24px !important;
    border-radius: 8px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3) !important;
}
.generate-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(255, 0, 127, 0.5) !important;
}
.custom-card {
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    background-color: rgba(20, 20, 30, 0.6) !important;
    backdrop-filter: blur(10px);
    border-radius: 12px !important;
    padding: 15px !important;
}
"""

def main():
    # Build Gradio Block Interface
    with gr.Blocks(css=custom_css, title="AetherVideo AI - Text to Video Pipeline") as demo:
        
        # Title Banner
        gr.HTML(
            """
            <div class="header-box">
                <h1 class="header-title">AetherVideo AI</h1>
                <p class="header-subtitle">State-of-the-Art Text to Video Generation Pipeline using ModelScope & Diffusers</p>
            </div>
            """
        )
        
        with gr.Row():
            # Inputs Column
            with gr.Column(scale=1, elem_classes="custom-card"):
                gr.Markdown("### 📝 Text Input & Prompts")
                prompt_input = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the action, scene, style (e.g. 'A futuristic robot cooking dinner in a cyberpunk kitchen, photorealistic, 4k')",
                    lines=3,
                    value="Spiderman surfing on high waves, photorealistic, cinematic lighting"
                )
                neg_prompt_input = gr.Textbox(
                    label="Negative Prompt (Optional)",
                    placeholder="What to exclude (e.g. 'low quality, blurry, text, watermark')",
                    lines=1
                )
                
                with gr.Accordion("⚙️ Generation Parameters", open=True):
                    steps_slider = gr.Slider(
                        label="Denoising Steps", minimum=10, maximum=60, value=25, step=1,
                        info="Higher values improve quality but increase generation time"
                    )
                    frames_slider = gr.Slider(
                        label="Number of Frames", minimum=8, maximum=32, value=16, step=1,
                        info="Model defaults to 16 frames (2s at 8fps)"
                    )
                    guidance_slider = gr.Slider(
                        label="Guidance Scale", minimum=1.0, maximum=20.0, value=9.0, step=0.5,
                        info="How closely to follow the prompt"
                    )
                    fps_slider = gr.Slider(
                        label="Output FPS", minimum=4, maximum=24, value=8, step=1,
                        info="Playback frame rate"
                    )
                    seed_input = gr.Number(
                        label="Reproducible Seed", value=-1, precision=0,
                        info="Set to -1 for a random generation"
                    )
                
                with gr.Accordion("⚡ VRAM & Hardware Settings", open=False):
                    opt_checkbox = gr.Checkbox(
                        label="Enable VRAM Memory Optimizations", value=True,
                        info="Recommended for GPUs with less than 12GB VRAM"
                    )
                    cpu_checkbox = gr.Checkbox(
                        label="Force CPU Fallback", value=False,
                        info="Run inference on the CPU (Warning: very slow)"
                    )
                
                generate_btn = gr.Button("🚀 Generate Video", elem_classes="generate-btn")
                
            # Outputs Column
            with gr.Column(scale=1, elem_classes="custom-card"):
                gr.Markdown("### 🎬 Generated Output")
                video_output = gr.Video(
                    label="Rendered Video", 
                    interactive=False
                )
                status_output = gr.Textbox(
                    label="Pipeline Status",
                    value="Ready. Click Generate Video to begin.",
                    interactive=False
                )
                
                gr.Examples(
                    examples=[
                        ["A gorgeous red panda playing with snow, cinematic lighting, 4k", "", 25, 16, 9.0, 8, 42],
                        ["A majestic spaceship approaching a planetary nebula, photorealistic", "", 30, 16, 9.5, 8, 1234],
                        ["A fast driving red sports car on a winding mountain road, sunset", "", 25, 16, 9.0, 8, 555]
                    ],
                    inputs=[
                        prompt_input, neg_prompt_input, steps_slider, frames_slider,
                        guidance_slider, fps_slider, seed_input
                    ]
                )

        # Wire up event handler
        generate_btn.click(
            fn=generate_video_fn,
            inputs=[
                prompt_input, neg_prompt_input, steps_slider, frames_slider,
                guidance_slider, fps_slider, seed_input, opt_checkbox, cpu_checkbox
            ],
            outputs=[video_output, status_output]
        )
        
        gr.Markdown(
            """
            ---
            <p style='text-align: center; color: #64748b; font-size: 0.85rem;'>
                Developed for Google Colab and Local Workstations. 
                Compatible with T4 and A100 GPU runtimes.
            </p>
            """
        )

    # Launch app
    # Set share=True if running in Colab to get a public link
    is_colab = "COLAB_GPU" in os.environ or "COCO_CONN_LINE" in os.environ
    demo.queue().launch(
        share=is_colab,
        server_name="0.0.0.0" if is_colab else "127.0.0.1",
        server_port=7860
    )

if __name__ == "__main__":
    main()
