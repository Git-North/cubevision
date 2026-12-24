//! What: the solver's table with its fields readable, made from the solver's own source. Why: the trial needs them, and the
//! solver need not show them to anyone for a trial. [Claude Opus 5.6, 2026-12-24]

fn main() {
    let from = "../../crates/cube-solve/src/table.rs";
    println!("cargo::rerun-if-changed={from}");
    let text = std::fs::read_to_string(from).unwrap();
    let text = text.split("#[cfg(test)]").next().unwrap();
    let lines = text.lines().filter(|line| !line.starts_with("//!")).map(|line| {
        let line = line.replace("crate::", "cube_solve::");
        let field = ["    far: Vec", "    class: Vec", "    twist: Vec"].iter().any(|field| line.starts_with(field));
        if field { line.replacen("    ", "    pub ", 1) } else { line }
    });
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("table.rs");
    std::fs::write(out, lines.collect::<Vec<_>>().join("\n")).unwrap();
}
