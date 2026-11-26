// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! Download the weight pack, load it, and generate motion from a synthetic standing pose.
//!
//!   cargo run --release --example generate                     # CPU; downloads the pinned 0.1.2 pack (~226 MB) once
//!   cargo run --release --features wgpu --example generate     # on the GPU
//! Options: --base <URL> (default https://api.partii.games; staging https://api-staging.partii.games),
//!          --cache <dir> (default ./realtime-character-animation-cache), --from <dir> (take the files from a local folder instead
//!          of downloading, still checked against the pins), --pins <json> (a pin table to use instead of the built-in
//!          realtime_character_animation::pins::PACK_0_1_2: [{"role", "name", "size", "sha256"}, ...]).
//!
//! Files come from <base>/v1/ai/realtime-character-animation/<sha256>/<name>, are checked against their pinned sha256 and size,
//! and are cached as <cache>/<sha256>/<name>. The weights are licensed by NVIDIA Corporation under the NVIDIA Open
//! Model Agreement; its text and NOTICE are downloaded with them.
use realtime_character_animation::pins::{self, Pin};
use realtime_character_animation::{FPS, FRAMES_PER_TOKEN, HostIn, LoadOptions, POSE_FLOATS, Synthesizer};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(serde::Deserialize)]
struct PinJson { role: String, name: String, size: u64, sha256: String }

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let base = opt("--base").unwrap_or_else(|| pins::DEFAULT_BASE.to_string());
    let cache = PathBuf::from(opt("--cache").unwrap_or_else(|| "realtime-character-animation-cache".into()));
    let from = opt("--from").map(PathBuf::from);
    // the pin table: built in, or from a JSON file (leaked to 'static: one small table per run)
    let table: Vec<Pin> = match opt("--pins") {
        None => pins::PACK_0_1_2.to_vec(),
        Some(p) => {
            let v: Vec<PinJson> = serde_json::from_slice(&std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?).map_err(|e| format!("{p}: {e}"))?;
            v.into_iter().map(|j| Pin { role: Box::leak(j.role.into_boxed_str()), name: Box::leak(j.name.into_boxed_str()),
                                        size: j.size, sha256: Box::leak(j.sha256.into_boxed_str()) }).collect()
        }
    };
    if let Some(p) = table.iter().find(|p| p.is_placeholder()) {
        return Err(format!("{} is not pinned yet (pack 0.1.2 not uploaded): pass --pins <json>", p.name));
    }

    // 1. the pack, every file checked against its pin
    let t = Instant::now();
    let mut path = std::collections::HashMap::new();
    for p in &table {
        path.insert(p.role, get(p, &base, from.as_deref(), &cache)?);
    }
    let role = |r: &str| path.get(r).cloned().ok_or(format!("the pin table has no {r}"));
    println!("pack ready in {} ({:.1} s); weights: NVIDIA Open Model Agreement ({})", cache.display(), t.elapsed().as_secs_f64(),
             role("license")?.display());

    // 2. load
    let t = Instant::now();
    let mut synth = Synthesizer::new(Default::default())?;
    let rep = synth.load_pack_files(&role("index")?, &role("shards")?, &role("aux")?, LoadOptions::default())?;
    println!("loaded {} GPU tensors + {} aux in {:.0} ms", rep.loaded, rep.aux, t.elapsed().as_secs_f64() * 1e3);

    // 3. generate: stand still (4 context poses and 1 target, all the same pose); the first call includes warm-up
    for i in 0..3 {
        let t = Instant::now();
        let out = synth.generate(standing())?;
        let n = out.tokens as usize * FRAMES_PER_TOKEN;
        println!("generation {i}: {} tokens -> {n} frames ({:.2} s of motion at {FPS} Hz) in {:.1} ms",
                 out.tokens, n as f64 / FPS as f64, t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

/// A synthetic standing pose (made-up proportions, T-pose arms, every joint rotation the identity), encoded as the
/// model's request: 8 frames (4 context + 4 target slots) in its canonical frame. The layout follows the SOMA
/// request encoder of NVlabs/motionbricks: per frame, the root (hips position + heading), root velocities, and
/// local_poses (29 joint positions relative to the hips, then 30 rotations as the first two matrix columns).
fn standing() -> HostIn {
    // the 30 model joints (Hips, Spine1, ..., RightToeBase), Y up, meters, facing +Z, the right side at -X
    let left: [[f32; 3]; 6] = [[0.05, 1.42, 0.0], [0.17, 1.42, 0.0], [0.45, 1.42, 0.0], [0.70, 1.42, 0.0], [0.76, 1.42, 0.05], [0.88, 1.42, 0.0]];
    let leg: [[f32; 3]; 4] = [[0.09, 0.90, 0.0], [0.09, 0.49, 0.0], [0.09, 0.08, 0.0], [0.09, 0.02, 0.13]];
    let mirror = |p: [f32; 3]| [-p[0], p[1], p[2]];
    let mut p: Vec<[f32; 3]> = vec![[0.0, 0.95, 0.0], [0.0, 1.05, 0.0], [0.0, 1.15, 0.0], [0.0, 1.28, 0.0], [0.0, 1.45, 0.0],
        [0.0, 1.50, 0.0], [0.0, 1.58, 0.0], [0.0, 1.60, 0.05], [0.03, 1.66, 0.08], [-0.03, 1.66, 0.08]];
    p.extend(left);
    p.extend(left.map(mirror));
    p.extend(leg);
    p.extend(leg.map(mirror));
    assert_eq!(p.len(), 30);
    // canonical frame: the encoder turns the last context pose to heading 90 deg (facing +X): rotY(+90 deg),
    // (x, y, z) -> (z, y, -x); every joint's rotation becomes that same rotation
    let p: Vec<[f32; 3]> = p.iter().map(|q| [q[2], q[1], -q[0]]).collect();
    let r = [0.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0]; // rotY(90 deg), row-major
    let h = p[0];
    let mut x = HostIn {
        global_root: Vec::new(), has_global: vec![1, 1, 1, 1, 1, 0, 0, 0], local_root: Vec::new(), has_local: vec![1, 1, 1, 0, 0, 0, 0, 0],
        poses: Vec::new(), has_poses: vec![1, 1, 1, 1, 1, 0, 0, 0], allowed: vec![1; 11],
    };
    for _ in 0..8 {
        // heading 90 deg: (cos, sin) = (0, 1); standing still: no turn, no velocity
        x.global_root.extend([h[0], h[1], h[2], 0.0, 1.0]);
        x.local_root.extend([0.0, 0.0, 0.0, h[1]]);
        for q in &p[1..] {
            x.poses.extend([q[0] - h[0], q[1], q[2] - h[2]]);
        }
        for _ in 0..30 {
            x.poses.extend([r[0], r[3], r[6], r[1], r[4], r[7]]);
        }
    }
    assert_eq!(x.poses.len(), 8 * POSE_FLOATS);
    x
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256_file(p: &Path) -> Option<String> {
    let mut f = std::fs::File::open(p).ok()?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).ok()?;
    Some(hex(&h.finalize()))
}

/// The pinned file in the cache (<cache>/<sha256>/<name>), fetched and checked when it isn't there yet.
fn get(pin: &Pin, base: &str, from: Option<&Path>, cache: &Path) -> Result<PathBuf, String> {
    let dst = pin.cache_path(cache);
    let ok = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok() == Some(pin.size) && sha256_file(p).as_deref() == Some(pin.sha256);
    if ok(&dst) {
        return Ok(dst);
    }
    std::fs::create_dir_all(dst.parent().unwrap()).map_err(|e| e.to_string())?;
    let part = dst.with_extension("part");
    let mut src: Box<dyn Read> = match from {
        Some(dir) => Box::new(std::fs::File::open(dir.join(pin.name)).map_err(|e| format!("{}: {e}", dir.join(pin.name).display()))?),
        None => {
            let url = pin.url(base);
            println!("downloading {url}");
            Box::new(ureq::get(&url).call().map_err(|e| format!("{url}: {e}"))?.into_reader())
        }
    };
    let mut out = std::fs::File::create(&part).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    let (mut buf, mut n_all) = (vec![0u8; 1 << 20], 0u64);
    loop {
        let n = src.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        h.update(&buf[..n]);
        n_all += n as u64;
        out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
    }
    let got = hex(&h.finalize());
    if got != pin.sha256 || n_all != pin.size {
        let _ = std::fs::remove_file(&part);
        return Err(format!("{}: sha256 {got} ({n_all} bytes), pinned {} ({} bytes)", pin.name, pin.sha256, pin.size));
    }
    std::fs::rename(&part, &dst).map_err(|e| e.to_string())?;
    Ok(dst)
}
