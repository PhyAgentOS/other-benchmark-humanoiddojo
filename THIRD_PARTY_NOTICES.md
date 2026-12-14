# Third-Party Notices

`benchmark-humanoiddojo` vendors or invokes the following open-source components:

1. **HumanoidDojo-Benchmark** (`upstream_dojo/`)
   - Repository: https://github.com/HumanoidDojo/HumanoidDojo-Benchmark
   - License: Apache License 2.0
   - Citation: *HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks* (arXiv:2612.11989).

2. **NVIDIA GEAR-SONIC Whole-Body Controller** (downloaded at runtime via `resource_prepare.py`)
   - Repository: https://huggingface.co/nvidia/GEAR-SONIC
   - Files: `model_decoder.onnx`, `model_encoder.onnx`
   - Used in-process via `onnxruntime` for 50 Hz -> 500 Hz whole-body control on the Unitree G1 humanoid.

3. **HumanoidDojo-Scenes** (downloaded at runtime via `resource_prepare.py`)
   - Dataset: https://huggingface.co/datasets/HumanoidLab/HumanoidDojo-Scenes
   - Archives: `xr1-h01-741-v1-assets.tar.gz`, `full40-render-control-assets.tar.gz`
