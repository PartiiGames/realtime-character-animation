// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! # realtime-character-animation
//!
//! Generates new full-body character motion from commands (run, sit, grab) with a neural model (NVIDIA MotionBricks),
//! not clip playback, on the GPU, natively and in the browser via
//! WebGPU, on [burn](https://burn.dev). By Partii (<https://partii.games>), the place to make games together.
//!
//! Give the model the last 4 poses of a character and 1 to 4 target poses; it returns 6 to 16 tokens of 4 frames
//! each (30 Hz) of full-body motion that gets there. One generation takes tens of milliseconds on a desktop GPU.
//!
//! ```no_run
//! use realtime_character_animation::{LoadOptions, Synthesizer};
//! # fn inputs() -> realtime_character_animation::HostIn { unimplemented!() }
//! // the 0.1.2 weight pack, downloaded once by the pins in `realtime_character_animation::pins` (examples/generate.rs does it)
//! let mut synth = Synthesizer::new(Default::default())?;
//! synth.load_pack("pack/model/pack-0.1.2.shards.json".as_ref(), LoadOptions::default())?;
//! let out = synth.generate(inputs())?;
//! println!("{} frames", out.tokens * 4);
//! # Ok::<(), String>(())
//! ```
//!
//! - [`Synthesizer`]: load the pack, generate (blocking natively, `async` for WebGPU in the browser).
//! - [`HostIn`]: one request in the model's tensor layout (batch 1, 8 frames: 4 context + 4 target poses).
//! - [`pack`]: the weight pack's format and a streaming loader (the browser loads it shard by shard).
//! - [`pins`]: the pack's files (name, size, sha256) and their content-addressed download URLs.
//!
//! Licences: this crate is MIT OR Apache-2.0. The model code it depends on, `realtime-character-animation-model`, and the weight
//! pack are licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement; read it (it ships with both) before
//! you use or distribute them. Uses NVIDIA MotionBricks; not made or endorsed by NVIDIA.
pub mod pack;
pub mod pins;
mod synth;

pub use model::soma_n1::Model;
pub use model::split::{AuxLoad, HostIn, Output, Pending, Tail, forward_host};
pub use pack::{LoadOptions, LoadReport, Loader};
pub use synth::Synthesizer;

/// The model code (NVIDIA Open Model Agreement): the generated parts and the ops they call.
pub use model;
/// Replacements for generated ops that cannot run on WebGPU, and the load adapters (from `realtime-character-animation-model`).
pub use model::webgpu_ops;
/// The fused ResConv1D blocks of the VQ decoder: `resconv::set_enabled` switches the fused kernel (A/B tests).
pub use model::resconv;

/// Frames per second of the generated motion.
pub const FPS: u32 = 30;
/// Frames per token: a generation of `n` tokens is `4 n` frames.
pub const FRAMES_PER_TOKEN: usize = 4;
/// Floats per output frame of `pred_global_motions` (root, joint positions, 6D rotations, contacts, ...).
pub const FRAME_FLOATS: usize = 366;
/// Frames in the output buffer (the valid ones are the first `4 * tokens`).
pub const MAX_FRAMES: usize = 64;
/// Floats per input pose (`local_poses` row): 29 joint positions relative to the hips + 30 6D rotations.
pub const POSE_FLOATS: usize = 267;

/// Partii's golden test vectors (the browser bench's binary format: index.json + <case>.in.bin). Internal.
#[doc(hidden)]
pub mod golden {
    #[derive(serde::Deserialize, Clone)]
    pub struct TensorSpec { pub name: String, pub dtype: String, pub dims: Vec<usize>, pub offset: usize, pub bytes: usize }
    #[derive(serde::Deserialize, Clone)]
    pub struct CaseSpec { pub case: String, pub tensors: Vec<TensorSpec> }
}
