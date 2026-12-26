//! `cubevision fetch-models`: the released models downloaded from GitHub, unpacked and checked against the
//! checksums their own description gives

use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

/// The models' zip of the latest release
pub const URL: &str = "https://github.com/10FX/cubevision/releases/latest/download/cubevision-models-v7.zip";

/// Largest zip and largest file taken: several times the released ones, far under a zip bomb
const MOST: u64 = 400 << 20;

/// How long the server may say nothing before the download is given up
const SILENT: Duration = Duration::from_secs(30);

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The files a models' folder holds: the two descriptions, the weights, the licence
fn wanted(name: &str) -> bool {
    name.ends_with(".onnx") || name.ends_with(".json") || name == "LICENSE.txt"
}

/// A models' zip unpacked into `dir`: its files by their own names (whatever folder the zip keeps them in),
/// nothing else, nothing outside `dir`. The names written.
pub fn unpack(zip: &[u8], dir: &Path) -> Result<Vec<String>> {
    let mut archive = zip::ZipArchive::new(Cursor::new(zip)).context("the download is not a zip")?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut written = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        // The last part of the name only: a zip cannot write outside the folder
        let name = entry.name().rsplit(['/', '\\']).next().unwrap_or_default().to_owned();
        if !wanted(&name) || name.starts_with('.') {
            continue;
        }
        if entry.size() > MOST {
            bail!("{name} in the zip is {} bytes: not a model", entry.size());
        }
        let mut data = Vec::with_capacity(entry.size() as usize);
        entry.by_ref().take(MOST).read_to_end(&mut data)?;
        std::fs::write(dir.join(&name), &data).with_context(|| format!("writing {}", dir.join(&name).display()))?;
        written.push(name);
    }
    if written.is_empty() {
        bail!("the zip holds no model");
    }
    written.sort();
    Ok(written)
}

/// Whether the weights in `dir` are those their descriptions tell: each variant's file against its sha256
/// (a description without one is taken as it is). The files checked.
pub fn verify(dir: &Path) -> Result<Vec<String>> {
    let mut checked = Vec::new();
    for description in ["cube-detector.json", "cube-reader.json"] {
        let path = dir.join(description);
        let text = std::fs::read_to_string(&path).with_context(|| format!("{} is missing", path.display()))?;
        let json: serde_json::Value =
            serde_json::from_str(&text).with_context(|| format!("{} is not a model's description", path.display()))?;
        for variant in json["variants"].as_object().into_iter().flat_map(|v| v.values()) {
            let (Some(file), Some(want)) = (variant["file"].as_str(), variant["sha256"].as_str()) else { continue };
            // A description may name any file: only one of this folder is read
            if file.contains(['/', '\\']) {
                bail!("{description} names a file outside the folder: {file}");
            }
            let data = std::fs::read(dir.join(file)).with_context(|| format!("{} is missing", dir.join(file).display()))?;
            let got = hex(&Sha256::digest(&data));
            if !got.eq_ignore_ascii_case(want) {
                bail!("{file} is not the file its description tells (sha256 {got}, expected {want}): fetch the models again");
            }
            checked.push(file.to_owned());
        }
    }
    Ok(checked)
}

/// The released models downloaded into `dir`, unless they are there already and whole
pub fn fetch(dir: &Path, url: &str) -> Result<()> {
    if let Ok(checked) = verify(dir)
        && !checked.is_empty()
    {
        println!("the models are already in {} ({} files checked)", dir.display(), checked.len());
        return Ok(());
    }
    println!("downloading {url}");
    let (written, checked) = download(dir, url, &mut |_, _| {})?;
    println!("{} files in {}, {} checked against their checksums: {}", written.len(), dir.display(), checked, written.join(", "));
    Ok(())
}

/// The models' zip downloaded, unpacked into `dir` and checked: the files written and how many were checked.
/// `progress` is told the bytes received so far, and how many are to come when the server says.
pub fn download(dir: &Path, url: &str, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<(Vec<String>, usize)> {
    // A server that goes silent ends the download with an error: ureq waits for ever by default. [Claude Opus 5.6, 2026-12-22]
    let agent = ureq::AgentBuilder::new().timeout_connect(SILENT).timeout_read(SILENT).build();
    let response = agent.get(url).call().with_context(|| format!("downloading {url}"))?;
    let all: Option<u64> = response.header("Content-Length").and_then(|length| length.parse().ok());
    let mut reader = response.into_reader().take(MOST);
    let mut zip = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        let n = reader.read(&mut chunk).context("the download stopped")?;
        if n == 0 {
            break;
        }
        zip.extend_from_slice(&chunk[..n]);
        progress(zip.len() as u64, all);
    }
    install(&zip, dir)
}

/// What: a models' zip put in `dir` once it is whole: unpacked in a folder of its own inside it, checked, then moved.
/// Why: unpacked in place, a full disk or a wrong checksum left broken weights over the good ones, and `present` took
/// them for models, so the window hid the error. The weights are moved before the descriptions, which `present` reads
/// first. A move that fails (Windows keeps a file in use) puts back what was there: new weights under old descriptions
/// would pass for models. [Claude Opus 5.6, 2026-12-22]
pub fn install(zip: &[u8], dir: &Path) -> Result<(Vec<String>, usize)> {
    let part = dir.join(".download");
    // Left by a download that was cut off
    let _ = std::fs::remove_dir_all(&part);
    let moved = (|| -> Result<(Vec<String>, usize)> {
        let mut written = unpack(zip, &part)?;
        let checked = verify(&part)?;
        if !present(&part) {
            bail!("the download lacks a part of the models");
        }
        written.sort_by_key(|name| name.ends_with(".json"));
        let old = part.join("old");
        std::fs::create_dir_all(&old).with_context(|| format!("making {}", old.display()))?;
        for (i, name) in written.iter().enumerate() {
            let (new, place, kept) = (part.join(name), dir.join(name), old.join(name));
            let aside = if place.is_file() { std::fs::rename(&place, &kept) } else { Ok(()) };
            if let Err(e) = aside.and_then(|()| std::fs::rename(&new, &place)) {
                for name in &written[..=i] {
                    if old.join(name).is_file() {
                        let _ = std::fs::rename(old.join(name), dir.join(name));
                    } else if name != &written[i] {
                        let _ = std::fs::remove_file(dir.join(name));
                    }
                }
                return Err(e).with_context(|| format!("writing {}", place.display()));
            }
        }
        written.sort();
        Ok((written, checked.len()))
    })();
    let _ = std::fs::remove_dir_all(&part);
    moved
}

/// What: whether a folder holds models: the two descriptions, and the weights of both variants, which loading them
/// needs. Why the weights too: a folder with the descriptions alone was taken for whole, and the button that downloads
/// them was gone. Their checksums are not read here (70 MB): `verify` does. [Claude Opus 5.6, 2026-12-22]
pub fn present(dir: &Path) -> bool {
    ["cube-detector.json", "cube-reader.json"].into_iter().all(|description| {
        let read = std::fs::read_to_string(dir.join(description)).ok();
        let Some(json) = read.and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok()) else { return false };
        ["full", "lite"].into_iter().all(|variant| {
            let file = json["variants"][variant]["file"].as_str();
            file.is_some_and(|file| !file.contains(['/', '\\']) && dir.join(file).is_file())
        })
    })
}

/// What: the models' folder when none is named: `models` beside the program when it is there or the program came with
/// its own `runtime` folder (the released zip), else `cubevision/models` in the user's `data` folder. Why not beside
/// the program always: an installed program's folder is often read-only, or wiped at each upgrade, and each build of
/// the sources asked for its own download. [Claude Opus 5.6, 2026-12-22]
pub fn folder(beside: Option<&Path>, data: Option<&Path>) -> Option<PathBuf> {
    let own = beside.map(|dir| dir.join("models"));
    let released = beside.is_some_and(|dir| dir.join("runtime").is_dir());
    match (own, data) {
        (Some(own), _) if released || own.is_dir() => Some(own),
        (_, Some(data)) => Some(data.join("cubevision").join("models")),
        (own, None) => own,
    }
}
