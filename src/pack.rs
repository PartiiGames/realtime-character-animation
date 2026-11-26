// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! The weight pack, version 0.1.2 (licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement; the release
//! folder holds the Agreement and its NOTICE beside the weights).
//!
//! A release folder's `model/` holds:
//! - `soma_int8-<hash>.shards`: the GPU part's weights (GPTQ int8 for the large matrices, f16 for the rest), as
//!   small burnpacks back to back ("shards", so a browser never holds the whole 226 MB);
//! - `soma_aux-<hash>.bpk`: one more burnpack with the CPU parts' constants (`aux.tail.*`, `aux.head.*`, `aux.ntab.*`)
//!   and any GPU tensors the int8 shards have no copy of (`aux.fill.*`);
//! - `pack-0.1.2.shards.json`: the index ([`PackIndex`]): shard lengths, tensor counts, file names and sha256s.
//!
//! [`Loader`] takes the shards one at a time in any order (the aux one included) and checks at [`Loader::finish`] that
//! every parameter was filled exactly once. [`load_pack`] does it from files, checking the sha256s.
use std::collections::BTreeSet;

use crate::{Model, Tail};
use burn_store::{BurnpackStore, ModuleSnapshot};

/// How the float parameters are kept on the device. Integer parameters are always cast to I32 (WebGPU has no i64).
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadOptions {
    /// Keep the Conv1d weights F16 on the device (~46 MB less; each layer is cast at use). Needs F16 on the device
    /// (WebGPU "shader-f16").
    pub conv_f16: bool,
    /// Keep every F16 parameter F16 (tests); default widens them to F32 at load.
    pub keep_f16: bool,
}

/// What a finished load placed.
#[derive(Clone, Debug)]
pub struct LoadReport {
    /// GPU parameters set from the int8 shards.
    pub loaded: u32,
    /// Pack tensors the split model leaves unused (the CPU tail's copies inside the whole-model int8 pack).
    pub unused: u32,
    /// Tensors of the aux shard (CPU parts' constants + GPU fills).
    pub aux: u32,
}

/// The streaming loader: feed it every shard of the pack ([`Loader::load_shard`]), then [`Loader::finish`].
pub struct Loader {
    opts: LoadOptions,
    loaded: u32,
    unused: u32,
    aux: Option<u32>,
    // GPU parameters no shard has filled yet (None before the first shard)
    missing: Option<BTreeSet<String>>,
}

impl Loader {
    pub fn new(opts: LoadOptions) -> Self {
        Loader { opts, loaded: 0, unused: 0, aux: None, missing: None }
    }

    fn gpu_store(&self, bytes: Vec<u8>) -> BurnpackStore {
        let store = BurnpackStore::from_bytes(Some(burn::tensor::Bytes::from_bytes_vec(bytes))).allow_partial(true);
        if self.opts.keep_f16 {
            store.with_from_adapter(model::webgpu_ops::IntCastAdapter::to(burn::tensor::DType::I32))
        } else {
            // F16 -> F32 only (burn's HalfPrecisionAdapter also narrows F32 -> F16), and i64 -> i32
            store.with_from_adapter(model::webgpu_ops::webgpu_load_adapter_with(self.opts.conv_f16))
        }
    }

    fn track_missing(&mut self, r: &burn_store::ApplyResult) {
        let now: BTreeSet<String> = r.missing.iter().map(|(p, _)| p.clone()).collect();
        self.missing = Some(match self.missing.take() {
            None => now,
            Some(m) => m.intersection(&now).cloned().collect(),
        });
    }

    /// Load one shard (a burnpack): the GPU part's tensors (named as in the whole-model int8 pack; renamed for the
    /// split model by `model::split::pack_remapper`), or the aux shard. Returns how many tensors it set. The bytes
    /// are freed when this returns, so memory peaks near one shard.
    pub fn load_shard(&mut self, gpu: &mut Model, tail: &mut Tail, bytes: Vec<u8>) -> Result<u32, String> {
        if is_aux_shard(&bytes) {
            if self.aux.is_some() {
                return Err("pack: a second aux shard".into());
            }
            let a = tail.load_aux(&bytes)?;
            // what the CPU parts didn't take are GPU fills (aux.fill.<GPU name>)
            let mut fill = 0;
            if a.tensors > a.applied {
                let store = self.gpu_store(bytes).remap(burn_store::KeyRemapper::new().add_pattern("^aux\\.fill\\.", "").map_err(s)?);
                let mut store = store;
                let r = gpu.load_from(&mut store).map_err(s)?;
                if !r.errors.is_empty() {
                    return Err(format!("pack fill: {} errors, first {:?}", r.errors.len(), r.errors[0]));
                }
                fill = r.applied.len() as u32;
                self.track_missing(&r);
            }
            if a.applied + fill != a.tensors {
                return Err(format!("aux shard: {} tensors, {} placed (CPU parts {}, GPU fills {fill})", a.tensors, a.applied + fill, a.applied));
            }
            self.aux = Some(a.tensors);
            return Ok(a.tensors);
        }
        let mut store = self.gpu_store(bytes).remap(model::split::pack_remapper());
        let r = gpu.load_from(&mut store).map_err(s)?;
        if !r.errors.is_empty() {
            return Err(format!("load: {} errors, first {:?}", r.errors.len(), r.errors[0]));
        }
        self.loaded += r.applied.len() as u32;
        self.unused += r.unused.len() as u32;
        self.track_missing(&r);
        Ok(r.applied.len() as u32)
    }

    /// Check the load is complete: every GPU parameter filled, the aux shard loaded (when this build has CPU parts),
    /// the expected number of pack tensors unused (a wrong rename shows as one more), and, when given, the index's
    /// tensor count matched.
    pub fn finish(&self, expected: Option<u32>) -> Result<LoadReport, String> {
        let rep = LoadReport { loaded: self.loaded, unused: self.unused, aux: self.aux.unwrap_or(0) };
        if Tail::ON && self.aux.is_none() {
            return Err("pack: no aux shard (the CPU parts' constants). realtime-character-animation needs a 0.1.2 pack or later".into());
        }
        match &self.missing {
            None => return Err("pack: nothing loaded".into()),
            Some(m) if !m.is_empty() => {
                return Err(format!("pack: {} GPU parameters not filled, first {}", m.len(), m.iter().next().unwrap()));
            }
            _ => {}
        }
        if self.unused != model::split::pack_unused_expected() {
            return Err(format!("pack: {} tensors unused, expected {}", self.unused, model::split::pack_unused_expected()));
        }
        if let Some(e) = expected {
            if rep.loaded + rep.unused + rep.aux != e {
                return Err(format!("pack: loaded {} + unused {} + aux {} tensors, the index says {e}", rep.loaded, rep.unused, rep.aux));
            }
        }
        Ok(rep)
    }
}

fn s(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Whether a burnpack is the aux shard: its metadata names `aux.` tensors (the generated names never start so).
pub fn is_aux_shard(bytes: &[u8]) -> bool {
    // burnpack: magic u32 "NRUB", version u16, metadata size u32, CBOR metadata
    if bytes.len() < 10 || bytes[..4] != 0x4255524Eu32.to_le_bytes() {
        return false;
    }
    let n = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
    let meta = &bytes[10..(10 + n).min(bytes.len())];
    ["aux.tail.", "aux.head.", "aux.ntab.", "aux.fill."].iter().any(|p| meta.windows(p.len()).any(|w| w == p.as_bytes()))
}

/// The pack index (`pack-<version>.shards.json`; written by Partii's tools/pack_aux.py).
#[derive(serde::Deserialize, Clone, Debug)]
pub struct PackIndex {
    /// Pack version ("0.1.2")
    #[serde(default)]
    pub version: Option<String>,
    /// The shards file, next to the index; absent in older packs (then `<index name without .json>`)
    #[serde(default)]
    pub file: Option<String>,
    /// sha256 of the shards file (hex)
    #[serde(default)]
    pub sha256: Option<String>,
    /// Byte length of each shard, in file order
    pub shards: Vec<u64>,
    /// Bytes of the shards file
    pub total: u64,
    /// Tensors in the whole pack (shards + aux)
    pub tensors: u32,
    /// The aux shard (0.1.2 and later)
    #[serde(default)]
    pub aux: Option<AuxEntry>,
}

#[derive(serde::Deserialize, Clone, Debug)]
pub struct AuxEntry {
    pub file: String,
    pub bytes: u64,
    pub tensors: u32,
    pub sha256: String,
}

impl PackIndex {
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Load a pack from its index file: the shards file and the aux shard are the files the index names, next to it.
pub fn load_pack(gpu: &mut Model, tail: &mut Tail, index_path: &std::path::Path, opts: LoadOptions) -> Result<LoadReport, String> {
    let ix = PackIndex::read(index_path)?;
    let dir = index_path.parent().unwrap_or(std::path::Path::new("."));
    let shards = match &ix.file {
        Some(f) => dir.join(f),
        None => index_path.with_extension(""),
    };
    let aux = ix.aux.as_ref().map(|a| dir.join(&a.file));
    load_pack_files(gpu, tail, &ix, &shards, aux.as_deref(), opts)
}

/// Load a pack from explicit paths (e.g. a cache keyed by sha256): stream the shards file shard by shard (one shard
/// in memory at a time), then the aux file, checking both against the index's sha256s and sizes.
pub fn load_pack_files(gpu: &mut Model, tail: &mut Tail, ix: &PackIndex, shards: &std::path::Path, aux: Option<&std::path::Path>,
                       opts: LoadOptions) -> Result<LoadReport, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut loader = Loader::new(opts);
    let mut f = std::io::BufReader::new(std::fs::File::open(shards).map_err(|e| format!("{}: {e}", shards.display()))?);
    let mut h = Sha256::new();
    for (i, &n) in ix.shards.iter().enumerate() {
        let mut buf = vec![0u8; n as usize];
        f.read_exact(&mut buf).map_err(|e| format!("{} shard {i}: {e}", shards.display()))?;
        h.update(&buf);
        loader.load_shard(gpu, tail, buf)?;
    }
    if let Some(want) = &ix.sha256 {
        let got = hex(&h.finalize());
        if &got != want {
            return Err(format!("{}: sha256 {got}, the index says {want}", shards.display()));
        }
    }
    if let Some(a) = &ix.aux {
        let p = aux.ok_or("the index names an aux shard but no path was given")?;
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let got = hex(&Sha256::digest(&b));
        if got != a.sha256 || b.len() as u64 != a.bytes {
            return Err(format!("{}: sha256 {got} ({} bytes), the index says {} ({} bytes)", p.display(), b.len(), a.sha256, a.bytes));
        }
        let n = loader.load_shard(gpu, tail, b)?;
        if n != a.tensors {
            return Err(format!("{}: {n} tensors, the index says {}", p.display(), a.tensors));
        }
    }
    loader.finish(Some(ix.tensors))
}
