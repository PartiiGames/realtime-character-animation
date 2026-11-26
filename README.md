Generates new full-body character motion from commands (run, sit, grab) with a neural model (NVIDIA MotionBricks), not clip playback, on the GPU, natively and in the browser via WebGPU, by Partii (https://partii.games), the place to make games together.

Give it a character's last 4 poses and 1 to 4 target poses; it returns 24 to 64 frames (30 Hz) of full-body motion
that gets there: walking, turning, sitting, reaching. It runs NVIDIA's MotionBricks model on
[burn](https://burn.dev): CPU (ndarray), wgpu natively (Vulkan, Metal, DX12), and WebGPU in the browser through
wasm, from the same code. One generation takes tens of milliseconds on a desktop GPU.

**Licences.** This crate is MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`). It depends on
`realtime-character-animation-model`, the model code, which is **licensed under the NVIDIA Open Model Agreement**, as is the
weight pack it loads (226 MB, fetched at runtime and never part of a crate). Read the Agreement (it ships with both)
before you use or redistribute them: pass it on, keep the NOTICE line "Licensed by NVIDIA Corporation under the
NVIDIA Open Model Agreement.", and use no NVIDIA branding. Uses NVIDIA MotionBricks; not made or endorsed by NVIDIA.

## Try it

```sh
cargo run --release --example generate                    # CPU
cargo run --release --features wgpu --example generate    # GPU
```

`examples/generate.rs` downloads the 0.1.2 weight pack (~226 MB, once), loads it, and generates from a synthetic
standing pose. The pack's files are pinned by sha256 in `realtime_character_animation::pins` and served content-addressed from
`https://api.partii.games/v1/ai/realtime-character-animation/<sha256>/<file>`; each download is checked against its pin and cached
as `<cache>/<sha256>/<file>` (`--base`, `--cache`, `--from <dir>`, `--pins <json>` override that).

## Use it

```rust,no_run
use realtime_character_animation::{HostIn, LoadOptions, Synthesizer};

let mut synth = Synthesizer::new(Default::default())?;            // the default device of the enabled backend
synth.load_pack("pack/model/pack-0.1.2.shards.json".as_ref(), LoadOptions::default())?;
let request: HostIn = todo!("4 context + 1..4 target poses in the model's layout (see examples/generate.rs)");
let out = synth.generate(request)?;                               // blocking; generate_async in the browser
let frames = &out.motion[..out.tokens as usize * 4 * realtime_character_animation::FRAME_FLOATS];
# Ok::<(), String>(())
```

- `Synthesizer`: one model on one device. `load_pack` / `load_pack_files` read the pack from disk (sha256-checked); in the browser,
  feed the shards to a `Loader` as they stream in (`Synthesizer::load_shard`).
- `HostIn`: one request, the model's 7 input tensors (batch 1, 8 frames).
- `Output`: `motion` (64 frames x 366 floats: root, joint positions, 6D rotations, foot contacts), `tokens` (the
  valid frames are the first `4 * tokens`).
- Features: `ndarray` (default, CPU), `wgpu` (GPU, with autotune), `wgpu-noat` (GPU, kernels picked up front, as the
  browser build uses).

## The weight pack (0.1.2)

Five files, all pinned in `realtime_character_animation::pins::PACK_0_1_2`: `pack-0.1.2.shards.json` (the index),
`soma_int8-<hash>.shards` (int8 + f16 weights as small burnpacks back to back), `soma_aux-<hash>.bpk` (the CPU parts'
constants), `LICENSE-NVIDIA-Open-Model-Agreement.txt` and `NOTICE.txt`. Redistribute them together.
