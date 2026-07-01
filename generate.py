import argparse
import sys
import os
import time

def parse_args():
    parser = argparse.ArgumentParser(
        description="Text-to-Video Generation CLI using ModelScope & Hugging Face Diffusers."
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        required=True,
        help="The textual description of the video you want to generate."
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="outputs/generation.mp4",
        help="Path to save the generated MP4 video (default: outputs/generation.mp4)."
    )
    parser.add_argument(
        "--steps", "-s",
        type=int,
        default=25,
        help="Number of denoising scheduler steps (default: 25)."
    )
    parser.add_argument(
        "--frames", "-f",
        type=int,
        default=16,
        help="Number of video frames to generate (default: 16)."
    )
    parser.add_argument(
        "--guidance-scale", "-g",
        type=float,
        default=9.0,
        help="Classifier-free guidance scale (default: 9.0)."
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=8,
        help="Frames per second for output video playback (default: 8)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Disable GPU memory optimizations (Model CPU Offloading / VAE Slicing)."
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force inference to run on the CPU (extremely slow!)."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Check if dependencies are missing (lazy check)
    try:
        from pipeline.generator import TextToVideoGenerator
    except ImportError:
        # Append parent directory to path just in case
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from pipeline.generator import TextToVideoGenerator

    device = "cpu" if args.cpu else None
    
    start_time = time.time()
    print("=" * 60)
    print("INITIALIZING TEXT-TO-VIDEO GENERATOR")
    print(f"Model ID:        damo-vilab/text-to-video-ms-1.7b")
    print(f"Force CPU:       {args.cpu}")
    print(f"Prompt:          '{args.prompt}'")
    print(f"Steps / Frames:  {args.steps} / {args.frames}")
    print(f"Seed:            {args.seed}")
    print("=" * 60)

    try:
        # Initialize generator
        generator = TextToVideoGenerator(
            device=device,
            use_float16=not args.cpu  # float16 is not supported on CPU for many operations
        )
        
        # Load model and apply optimizations
        optimize_memory = not args.no_optimize
        generator.load_pipeline(optimize_memory=optimize_memory)
        
        # Generate frames
        frames = generator.generate(
            prompt=args.prompt,
            num_inference_steps=args.steps,
            num_frames=args.frames,
            guidance_scale=args.guidance_scale,
            seed=args.seed
        )
        
        # Save video file
        generator.save_video(
            frames=frames,
            output_path=args.output,
            fps=args.fps
        )
        
        elapsed = time.time() - start_time
        print("=" * 60)
        print(f"SUCCESS: Video generated in {elapsed:.2f} seconds!")
        print(f"File saved to: {os.path.abspath(args.output)}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nERROR running generation pipeline: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
