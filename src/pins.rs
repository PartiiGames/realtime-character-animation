// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Partii Games LLC
//! The weight pack's files, pinned by sha256, and where to download them.
//!
//! Partii serves model files content-addressed: `<base>/v1/ai/realtime-character-animation/<sha256>/<file>` (public, immutable,
//! Range requests supported). Check every download against its pin's sha256 and size, and cache it by hash.
//! The weights are licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement; the Agreement and its
//! NOTICE are pinned with them ([`PACK_0_1_2`] `LICENSE` and `NOTICE` entries) and belong next to the weights wherever
//! you redistribute them.

/// One pinned file.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    /// What it is in the pack: "index", "shards", "aux", "license", "notice"
    pub role: &'static str,
    pub name: &'static str,
    pub size: u64,
    /// sha256, lowercase hex
    pub sha256: &'static str,
}

/// Default download host (staging: <https://api-staging.partii.games>).
pub const DEFAULT_BASE: &str = "https://api.partii.games";
/// The crate name the pack files are served under.
pub const CRATE: &str = "realtime-character-animation";

/// A placeholder sha256 (all zeros): a file not uploaded yet.
pub const PLACEHOLDER: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Weight pack 0.1.2 (uploaded 2026-11-26; every file re-downloaded from prod and checked against these hashes).
pub const PACK_0_1_2: &[Pin] = &[
    Pin { role: "index", name: "pack-0.1.2.shards.json", size: 667,
          sha256: "efffbabdb71bc86c58eeb453aba0ce32cd1dda5ce6b964d64fce0ce7804e9bcb" },
    Pin { role: "shards", name: "soma_int8-be4b3d633437.shards", size: 225993984,
          sha256: "be4b3d633437a38b401c4cdf826306324c50a563b4fcbe3d261258470a1ee9ca" },
    Pin { role: "aux", name: "soma_aux-0e2e9c73319c.bpk", size: 43524,
          sha256: "0e2e9c73319c4314052ee353eab4f037214abcc34783b193c1f4252a5f6d6393" },
    Pin { role: "license", name: "LICENSE-NVIDIA-Open-Model-Agreement.txt", size: 41306,
          sha256: "64ed7bb38a5214e3da37b911d98de8e63dbc9ea26480ccec85668880aa18a1ba" },
    Pin { role: "notice", name: "NOTICE.txt", size: 582,
          sha256: "943adffd633c1bf0a6a01584135a30eef61f7afa80a119590a130dbaacc1e7a0" },
];

impl Pin {
    /// `<base>/v1/ai/realtime-character-animation/<sha256>/<name>`
    pub fn url(&self, base: &str) -> String {
        format!("{}/v1/ai/{CRATE}/{}/{}", base.trim_end_matches('/'), self.sha256, self.name)
    }

    /// Where a cache keyed by hash keeps it: `<cache>/<sha256>/<name>`.
    pub fn cache_path(&self, cache: &std::path::Path) -> std::path::PathBuf {
        cache.join(self.sha256).join(self.name)
    }

    pub fn is_placeholder(&self) -> bool {
        self.sha256 == PLACEHOLDER
    }
}

/// The pin of `role` in a pin table.
pub fn find<'a>(pins: &'a [Pin], role: &str) -> Option<&'a Pin> {
    pins.iter().find(|p| p.role == role)
}
