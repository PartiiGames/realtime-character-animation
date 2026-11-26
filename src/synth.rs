// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
use burn::tensor::{Device, IntDType};

use crate::pack::{LoadOptions, LoadReport, Loader};
use crate::{HostIn, Model, Output, Tail};

/// The model on one device, with its CPU parts: load the weight pack, then generate.
///
/// Natively, `Device::default()` is the wgpu device with the `wgpu` feature (Vulkan, Metal, DX12) and the CPU
/// (burn ndarray) otherwise. In the browser, set up WebGPU first (burn-wgpu's `init_setup_async`), then call
/// [`Synthesizer::generate_async`].
pub struct Synthesizer {
    model: Model,
    tail: Tail,
    device: Device,
}

impl Synthesizer {
    /// An empty model on `device` (parameters are allocated as the pack loads). The model's integers are int32
    /// throughout: this configures the device's default int dtype, so call it before anything else touches it.
    pub fn new(mut device: Device) -> Result<Self, String> {
        if let Err(e) = device.configure(IntDType::I32) {
            let m = format!("{e:?}");
            if !m.contains("AlreadyInitialized") {
                return Err(format!("configure the device: {m}"));
            }
        }
        Ok(Synthesizer { model: Model::new(&device), tail: Tail::new(), device })
    }

    /// Load the weight pack from its index file (`model/pack-0.1.2.shards.json` of a release folder), checking the
    /// files' sha256s against the index.
    pub fn load_pack(&mut self, index: &std::path::Path, opts: LoadOptions) -> Result<LoadReport, String> {
        crate::pack::load_pack(&mut self.model, &mut self.tail, index, opts)
    }

    /// As `load_pack`, with the files' paths given (a download cache keyed by sha256: see [`crate::pins`]).
    pub fn load_pack_files(&mut self, index: &std::path::Path, shards: &std::path::Path, aux: &std::path::Path, opts: LoadOptions) -> Result<LoadReport, String> {
        let ix = crate::pack::PackIndex::read(index)?;
        crate::pack::load_pack_files(&mut self.model, &mut self.tail, &ix, shards, Some(aux), opts)
    }

    /// Load the pack from bytes you fetched yourself, one shard at a time: see [`Loader`].
    pub fn load_shard(&mut self, loader: &mut Loader, shard: Vec<u8>) -> Result<u32, String> {
        loader.load_shard(&mut self.model, &mut self.tail, shard)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// One generation, blocking until the result is back (native).
    #[cfg(not(target_family = "wasm"))]
    pub fn generate(&self, x: HostIn) -> Result<Output, String> {
        check(&x)?;
        let t0 = std::time::Instant::now();
        let now = || t0.elapsed().as_secs_f64() * 1e3;
        crate::forward_host(&self.model, &self.tail, &self.device, x).read_blocking(&self.tail, now)
    }

    /// One generation without blocking (WebGPU in the browser reads back asynchronously). `now`: a clock in ms
    /// (`performance.now()` in the browser), used for [`Output::tail_ms`].
    pub async fn generate_async(&self, x: HostIn, now: impl Fn() -> f64) -> Result<Output, String> {
        check(&x)?;
        crate::forward_host(&self.model, &self.tail, &self.device, x).read(&self.tail, now).await
    }
}

/// The input lengths of one request (batch 1, 8 frames).
fn check(x: &HostIn) -> Result<(), String> {
    let want = [
        ("global_root", x.global_root.len(), 8 * 5),
        ("has_global", x.has_global.len(), 8),
        ("local_root", x.local_root.len(), 8 * 4),
        ("has_local", x.has_local.len(), 8),
        ("poses", x.poses.len(), 8 * crate::POSE_FLOATS),
        ("has_poses", x.has_poses.len(), 8),
        ("allowed", x.allowed.len(), 11),
    ];
    for (n, got, w) in want {
        if got != w {
            return Err(format!("{n}: {got} values, want {w}"));
        }
    }
    Ok(())
}
