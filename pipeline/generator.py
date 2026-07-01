import os
import torch
import logging
from typing import Optional, List
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class TextToVideoGenerator:
    """
    A pipeline wrapper for Text-to-Video generation using ModelScope's text-to-video-ms-1.7b model
    integrated with Hugging Face's diffusers library.
    """
    def __init__(
        self,
        model_id: str = "damo-vilab/text-to-video-ms-1.7b",
        device: Optional[str] = None,
        use_float16: bool = True
    ):
        self.model_id = model_id
        self.use_float16 = use_float16
        
        # Auto-detect CUDA if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Using device: {self.device}")
        
        # Choose data type based on hardware
        if self.device == "cuda" and self.use_float16:
            self.torch_dtype = torch.float16
            self.variant = "fp16"
        else:
            self.torch_dtype = torch.float32
            self.variant = None
            logger.info("CUDA not available or float16 disabled. Running in FP32 mode.")

        self.pipeline = None

    def load_pipeline(self, optimize_memory: bool = True):
        """
        Loads the pre-trained diffusion pipeline from Hugging Face Hub.
        """
        from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
        
        logger.info(f"Loading pipeline for model: {self.model_id}...")
        try:
            self.pipeline = DiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.torch_dtype,
                variant=self.variant
            )
            
            # Configure scheduler (DPMSolverMultistepScheduler is recommended for faster generation)
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config
            )
            
            # Apply memory optimizations
            if self.device == "cuda":
                if optimize_memory:
                    logger.info("Enabling memory optimizations (Model CPU Offload & VAE Slicing)...")
                    try:
                        self.pipeline.enable_model_cpu_offload()
                        self.pipeline.enable_vae_slicing()
                    except Exception as e:
                        logger.warning(f"Failed to enable model CPU offloading: {e}. Moving model directly to GPU instead.")
                        self.pipeline = self.pipeline.to("cuda")
                else:
                    logger.info("Moving pipeline directly to GPU...")
                    self.pipeline = self.pipeline.to("cuda")
            else:
                logger.info("Running pipeline on CPU.")
                
            logger.info("Pipeline loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading Diffusion Pipeline: {e}")
            raise e

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_inference_steps: int = 25,
        num_frames: int = 16,
        guidance_scale: float = 9.0,
        seed: Optional[int] = None,
    ) -> List[np.ndarray]:
        """
        Generates video frames based on the text prompt.
        
        Args:
            prompt: Text describing the video content.
            negative_prompt: Text describing things to exclude from the video.
            num_inference_steps: Denoising steps (higher is better but slower).
            num_frames: Total number of frames generated. Model defaults to 16.
            guidance_scale: Classifier-free guidance scale.
            seed: Random seed for reproducibility.
            
        Returns:
            List of video frames as NumPy arrays.
        """
        if self.pipeline is None:
            logger.info("Pipeline not pre-loaded. Loading with default settings...")
            self.load_pipeline()
            
        logger.info(f"Generating video for prompt: '{prompt}'...")
        
        # Reproducible generation
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            
        try:
            # Generate frames
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                num_frames=num_frames,
                guidance_scale=guidance_scale,
                generator=generator
            )
            # Extracted frames list (first batch)
            frames = output.frames[0]
            logger.info(f"Successfully generated {len(frames)} frames.")
            return frames
        except Exception as e:
            logger.error(f"Error during video generation: {e}")
            raise e

    def save_video(self, frames: List[np.ndarray], output_path: str, fps: int = 8) -> str:
        """
        Saves video frames to an MP4 video file.
        
        Args:
            frames: Generated video frames.
            output_path: Path where video file will be saved.
            fps: Frame rate for the output video.
            
        Returns:
            The output path of the saved video.
        """
        from diffusers.utils import export_to_video
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        logger.info(f"Exporting frames to video: {output_path} (FPS: {fps})...")
        try:
            saved_path = export_to_video(frames, output_video_path=output_path, fps=fps)
            logger.info(f"Video saved successfully at: {saved_path}")
            return saved_path
        except Exception as e:
            logger.error(f"Error saving video: {e}")
            raise e
