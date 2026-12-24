//! Folders of compiled models that last from one start of the program to the next.
//!
//! What: a folder per model and batch size, with a note of what its content was made from. Why: Core ML takes 2.5 s to compile
//! the two models and 0.2 s to open them compiled, but ONNX Runtime tells its entries apart by the graph alone: a run of 8
//! images was given the program for one, and new weights would be given the old ones. All of it can be deleted at any time.
//! [Claude Opus 5.6, 2026-12-24]

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

const NOTE: &str = "made-from.txt";

pub struct Kept {
    dir: PathBuf,
    made_from: String,
}

impl Kept {
    /// What: the folder `name` under `root`, emptied unless its note says it was made from `model` by `engine`. None when it
    /// cannot be made: the program then compiles at each start. Why emptied, not a folder per content: old ones, of 60 MB
    /// each, would pile up. [Claude Opus 5.6, 2026-12-24]
    pub fn open(root: &Path, name: &str, model: &[u8], engine: &str) -> Option<Kept> {
        let mut hasher = DefaultHasher::new();
        model.hash(&mut hasher);
        let kept = Kept { dir: root.join(name), made_from: format!("{:016x} {} {engine}", hasher.finish(), model.len()) };
        if std::fs::read_to_string(kept.dir.join(NOTE)).is_ok_and(|note| note == kept.made_from) {
            return Some(kept);
        }
        kept.clear();
        std::fs::create_dir_all(&kept.dir).ok().map(|()| kept)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What: notes that the content is whole. Why only once the models are open: a start that was cut short leaves no note,
    /// so the next one begins anew. A note that cannot be written costs time at the next start, nothing else.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn done(&self) {
        let _ = std::fs::write(self.dir.join(NOTE), &self.made_from);
    }

    pub fn clear(&self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a compiled model is used again for other weights, for another ONNX Runtime, or after a start that was cut
    /// short, or if a good one is thrown away. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn only_what_was_made_from_the_same_model_is_used_again() {
        let root = std::env::temp_dir().join(format!("cube-infer-{}-kept", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let open = |model: &[u8], engine: &str| Kept::open(&root, "reader-8", model, engine).unwrap();
        let compiled = |kept: &Kept| kept.dir().join("compiled");
        let kept = open(b"weights", "1.32");
        std::fs::write(compiled(&kept), "program").unwrap();
        // No note yet: as if the program had been stopped while compiling
        let kept = open(b"weights", "1.32");
        assert!(!compiled(&kept).exists());
        for (model, engine) in [(&b"weights"[..], "1.33"), (b"others!", "1.32")] {
            let kept = open(b"weights", "1.32");
            std::fs::write(compiled(&kept), "program").unwrap();
            kept.done();
            assert!(compiled(&open(b"weights", "1.32")).exists());
            assert!(!compiled(&open(model, engine)).exists(), "{engine}");
        }
        // Where no folder can be made there is none, and no error
        std::fs::write(root.join("file"), "").unwrap();
        assert!(Kept::open(&root.join("file"), "reader-8", b"weights", "1.32").is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
