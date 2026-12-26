//! The models' zip unpacked and checked, without the network

use std::io::Write;
use std::path::{Path, PathBuf};

use cubevision::fetch::{download, folder, install, present, unpack, verify};
use sha2::{Digest, Sha256};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cubevision-fetch-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn sha(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn zipped(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, data) in files {
        writer.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn descriptions(detector: &[u8], reader: &[u8]) -> (String, String) {
    (
        format!(
            r#"{{"variants":{{"full":{{"file":"cube-detector.fp16.onnx","sha256":"{}"}},"lite":{{"file":"cube-detector.fp32.onnx"}}}}}}"#,
            sha(detector)
        ),
        format!(
            r#"{{"variants":{{"full":{{"file":"cube-reader.fp16.onnx","size":224,"sha256":"{}"}},"lite":{{"file":"cube-reader.fp32.onnx","size":224}}}}}}"#,
            sha(reader).to_uppercase()
        ),
    )
}

#[test]
fn a_models_zip_is_unpacked_flat_and_checked() {
    let dir = scratch("good");
    let (d, r) = descriptions(b"detector weights", b"reader weights");
    let zip = zipped(&[
        ("cubevision-models-v7/cube-detector.json", d.as_bytes()),
        ("cubevision-models-v7/cube-reader.json", r.as_bytes()),
        ("cubevision-models-v7/cube-detector.fp16.onnx", b"detector weights"),
        ("cubevision-models-v7/cube-reader.fp16.onnx", b"reader weights"),
        ("cubevision-models-v7/LICENSE.txt", b"Apache-2.0"),
        // Not models: left out, wherever they would land
        ("cubevision-models-v7/run.bat", b"echo"),
        ("../../evil.onnx.exe", b"no"),
        ("cubevision-models-v7/.hidden.json", b"{}"),
    ]);
    let written = unpack(&zip, &dir).unwrap();
    assert_eq!(written, ["LICENSE.txt", "cube-detector.fp16.onnx", "cube-detector.json", "cube-reader.fp16.onnx", "cube-reader.json"]);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 5);
    assert_eq!(verify(&dir).unwrap(), ["cube-detector.fp16.onnx", "cube-reader.fp16.onnx"]);
}

#[test]
fn a_zip_cannot_write_outside_the_folder() {
    let dir = scratch("inside").join("models");
    let zip = zipped(&[("../escaped.onnx", b"weights"), ("a\\..\\..\\other.json", b"{}")]);
    assert_eq!(unpack(&zip, &dir).unwrap(), ["escaped.onnx", "other.json"]);
    assert!(dir.join("escaped.onnx").is_file() && !dir.parent().unwrap().join("escaped.onnx").exists());
}

#[test]
fn weights_that_are_not_the_ones_described_are_refused() {
    let dir = scratch("bad");
    let (d, r) = descriptions(b"detector weights", b"reader weights");
    let zip = zipped(&[
        ("cube-detector.json", d.as_bytes()),
        ("cube-reader.json", r.as_bytes()),
        ("cube-detector.fp16.onnx", b"detector weights"),
        ("cube-reader.fp16.onnx", b"cut short"),
    ]);
    unpack(&zip, &dir).unwrap();
    let error = verify(&dir).unwrap_err().to_string();
    assert!(error.contains("cube-reader.fp16.onnx") && error.contains("fetch the models again"), "{error}");
    // Weights missing, a description missing, a description that names a file elsewhere
    std::fs::remove_file(dir.join("cube-reader.fp16.onnx")).unwrap();
    assert!(format!("{:#}", verify(&dir).unwrap_err()).contains("is missing"));
    std::fs::write(dir.join("cube-reader.json"), r#"{"variants":{"full":{"file":"../secret","sha256":"00"}}}"#).unwrap();
    assert!(verify(&dir).unwrap_err().to_string().contains("outside the folder"));
    std::fs::remove_file(dir.join("cube-reader.json")).unwrap();
    assert!(format!("{:#}", verify(&dir).unwrap_err()).contains("cube-reader.json"));
    // Not a zip, an empty zip
    assert!(unpack(b"not a zip", &dir).unwrap_err().to_string().contains("not a zip"));
    assert!(unpack(&zipped(&[("readme.md", b"hello")]), &dir).unwrap_err().to_string().contains("no model"));
}

/// A models' zip whose weights are `reader` where its description tells those of "reader weights"
fn models(reader: &[u8]) -> Vec<u8> {
    let (d, r) = descriptions(b"detector weights", b"reader weights");
    zipped(&[
        ("cube-detector.json", d.as_bytes()),
        ("cube-reader.json", r.as_bytes()),
        ("cube-detector.fp16.onnx", b"detector weights"),
        ("cube-detector.fp32.onnx", b"detector weights"),
        ("cube-reader.fp16.onnx", reader),
        ("cube-reader.fp32.onnx", b"reader weights"),
    ])
}

/// Breaks if a download that cannot be put in place whole spoils the models already there, or one that lacks a file the
/// descriptions name is taken. [Claude Opus 5.6, 2026-12-22]
#[test]
fn a_download_is_put_in_place_whole_or_not_at_all() {
    let dir = scratch("whole");
    install(&models(b"reader weights"), &dir).unwrap();
    let before = |name: &str| std::fs::read(dir.join(name)).ok();
    let (d, r) = descriptions(b"new detector", b"new reader");
    let files: [(&str, &[u8]); 6] = [
        ("cube-detector.json", d.as_bytes()),
        ("cube-reader.json", r.as_bytes()),
        ("cube-detector.fp16.onnx", b"new detector"),
        ("cube-detector.fp32.onnx", b"new detector"),
        ("cube-reader.fp16.onnx", b"new reader"),
        ("cube-reader.fp32.onnx", b"new reader"),
    ];
    let lacking = install(&zipped(&files[..5]), &dir).unwrap_err().to_string();
    assert!(lacking.contains("lacks a part"), "{lacking}");
    // A folder in the place of the last weights: those moved before them are put back
    std::fs::remove_file(dir.join("cube-reader.fp32.onnx")).unwrap();
    std::fs::create_dir(dir.join("cube-reader.fp32.onnx")).unwrap();
    assert!(install(&zipped(&files), &dir).is_err());
    assert_eq!(before("cube-detector.fp16.onnx").as_deref(), Some(&b"detector weights"[..]));
    assert!(verify(&dir).is_ok(), "the descriptions and the weights there still fit");
    std::fs::remove_dir(dir.join("cube-reader.fp32.onnx")).unwrap();
    install(&zipped(&files), &dir).unwrap();
    assert_eq!(before("cube-detector.fp16.onnx").as_deref(), Some(&b"new detector"[..]));
    assert!(present(&dir) && !dir.join(".download").exists());
}

/// Breaks if a bad download leaves anything in the folder, or spoils the models already there: the window would take
/// broken weights for models and hide the error. [Claude Opus 5.6, 2026-12-22]
#[test]
fn a_bad_download_changes_nothing() {
    let dir = scratch("staged");
    assert!(install(&models(b"cut short"), &dir).is_err());
    assert!(!present(&dir), "a failed download is not models");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "it leaves nothing behind");
    let (written, checked) = install(&models(b"reader weights"), &dir).unwrap();
    assert_eq!((written.len(), checked), (6, 2));
    assert!(present(&dir));
    for bad in [models(b"cut short"), b"not a zip".to_vec()] {
        assert!(install(&bad, &dir).is_err());
        assert!(present(&dir) && verify(&dir).is_ok(), "the models that were there are whole");
    }
    // Weights that went missing: not whole any more, so the download is offered again
    std::fs::remove_file(dir.join("cube-detector.fp32.onnx")).unwrap();
    assert!(!present(&dir));
    // Descriptions that are broken, or name nothing
    install(&models(b"reader weights"), &dir).unwrap();
    let elsewhere = r#"{"variants":{"full":{"file":"../whole.onnx"},"lite":{"file":"../whole.onnx"}}}"#;
    std::fs::write(dir.parent().unwrap().join("whole.onnx"), b"weights").unwrap();
    for broken in ["{", "{}", r#"{"variants":{}}"#, r#"{"variants":{"full":{"file":"cube-reader.fp16.onnx"}}}"#, elsewhere] {
        std::fs::write(dir.join("cube-reader.json"), broken).unwrap();
        assert!(!present(&dir), "{broken}");
    }
}

/// Breaks if a download is not fetched, told as it goes and put in the folder, or a server's error is hidden.
/// The server is one of the test's own, on this machine. [Claude Opus 5.6, 2026-12-22]
#[test]
fn models_are_downloaded_and_put_in_place() {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let address = server.server_addr().to_ip().unwrap();
    std::thread::spawn(move || {
        for request in server.incoming_requests() {
            let found = request.url() == "/models.zip";
            let (status, body) = if found { (200, models(b"reader weights")) } else { (404, Vec::new()) };
            let _ = request.respond(tiny_http::Response::from_data(body).with_status_code(status));
        }
    });
    let dir = scratch("server");
    let mut told = Vec::new();
    let (written, checked) = download(&dir, &format!("http://{address}/models.zip"), &mut |got, all| told.push((got, all))).unwrap();
    assert_eq!((written.len(), checked), (6, 2));
    let &(got, all) = told.last().expect("the progress is told");
    assert_eq!(all, Some(got));
    assert!(download(&dir, &format!("http://{address}/none.zip"), &mut |_, _| {}).is_err());
    assert!(present(&dir));
}

/// Breaks if the released zip's models are looked for away from it, or an installed program would write beside
/// itself, where it may not. [Claude Opus 5.6, 2026-12-22]
#[test]
fn the_models_folder_is_the_programs_own_or_the_users() {
    let beside = scratch("beside");
    std::fs::create_dir_all(&beside).unwrap();
    let data = Path::new("/data");
    let users = Some(data.join("cubevision").join("models"));
    assert_eq!(folder(Some(&beside), Some(data)), users);
    assert_eq!(folder(None, Some(data)), users);
    // Nowhere else is known: beside the program, as before
    assert_eq!(folder(Some(&beside), None), Some(beside.join("models")));
    assert_eq!(folder(None, None), None);
    std::fs::create_dir_all(beside.join("runtime")).unwrap();
    assert_eq!(folder(Some(&beside), Some(data)), Some(beside.join("models")));
    std::fs::remove_dir_all(beside.join("runtime")).unwrap();
    std::fs::create_dir_all(beside.join("models")).unwrap();
    assert_eq!(folder(Some(&beside), Some(data)), Some(beside.join("models")));
}
