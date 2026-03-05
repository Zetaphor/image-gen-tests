#!/usr/bin/env python3
import argparse
from pathlib import Path

from diffusers import OnnxStableDiffusionPipeline

from pipeline_openvino_stable_diffusion import OpenVINOStableDiffusionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate images with small-stable-diffusion-v0 on CPU via OpenVINO."
    )
    parser.add_argument("prompt", help="Prompt used to generate the image.")
    parser.add_argument(
        "--negative-prompt",
        default="",
        help="Optional negative prompt.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Number of inference steps (default: 30).",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory where generated images are written.",
    )
    parser.add_argument(
        "--output-name",
        default="generated.png",
        help="Filename for the first generated image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_pipe = OnnxStableDiffusionPipeline.from_pretrained(
        "OFA-Sys/small-stable-diffusion-v0",
        revision="onnx",
        provider="CPUExecutionProvider",
    )
    openvino_pipe = OpenVINOStableDiffusionPipeline.from_onnx_pipeline(onnx_pipe)

    images = openvino_pipe(
        args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
    ).images

    output_path = output_dir / args.output_name
    images[0].save(output_path)
    print(f"Saved image to: {output_path}")


if __name__ == "__main__":
    main()
