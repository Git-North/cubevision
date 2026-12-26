//! A model's file rewritten so that Core ML can run it in fewer pieces.
//!
//! What: `without_hard_swish` replaces each HardSwish of an ONNX file by the sums it stands for, x * clip(x / 6 + 0.5, 0, 1).
//! Why: ONNX Runtime's Core ML provider has no HardSwish, so the detector was cut at each of its 20, with a hand-over to the
//! processor at every cut. The weights stay as they are: nothing is trained or exported again. Why by hand and not with
//! a protobuf crate: a file is a list of numbered fields, and all but a few are copied as they stand.
//! [Claude Opus 5.6, 2026-12-24]

use anyhow::{Context, Result, bail};

// The numbers of the fields read or written here, from onnx.proto
const MODEL_GRAPH: u64 = 7;
const GRAPH_NODE: u64 = 1;
const GRAPH_INITIALIZER: u64 = 5;
const NODE_INPUT: u64 = 1;
const NODE_OUTPUT: u64 = 2;
const NODE_NAME: u64 = 3;
const NODE_OP: u64 = 4;
const TENSOR_TYPE: u64 = 2;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW: u64 = 9;

/// The numbers HardSwish is made of, under names no exporter gives. [Claude Opus 5.6, 2026-12-24]
const NUMBERS: [(&str, f32); 4] =
    [("cubevision_sixth", 1.0 / 6.0), ("cubevision_half", 0.5), ("cubevision_zero", 0.0), ("cubevision_one", 1.0)];

/// One field of a protobuf message: its number, what it holds, and all its bytes
struct Field<'a> {
    number: u64,
    /// The content of a field with a length (text, bytes, a message); empty for the others
    body: &'a [u8],
    whole: &'a [u8],
}

fn varint(bytes: &mut &[u8]) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = bytes.split_first().context("the file ends in the middle of a number")?;
        *bytes = rest;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
    }
    bail!("a number in the file is too long")
}

/// What: the fields of a message, in their order. Why it checks every length: a damaged download must be an error that is
/// told, never a panic. [Claude Opus 5.6, 2026-12-24]
fn fields(mut bytes: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut out = Vec::new();
    while !bytes.is_empty() {
        let start = bytes;
        let tag = varint(&mut bytes)?;
        let length = match tag & 7 {
            0 => {
                varint(&mut bytes)?;
                0
            }
            1 => 8,
            2 => varint(&mut bytes)?,
            5 => 4,
            other => bail!("a field of an unknown kind ({other})"),
        };
        let length = usize::try_from(length).ok().filter(|length| *length <= bytes.len()).context("a field is longer than the file")?;
        let (body, rest) = bytes.split_at(length);
        let whole = &start[..start.len() - rest.len()];
        out.push(Field { number: tag >> 3, body: if tag & 7 == 2 { body } else { &[] }, whole });
        bytes = rest;
    }
    Ok(out)
}

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn put(out: &mut Vec<u8>, number: u64, body: &[u8]) {
    put_varint(out, number << 3 | 2);
    put_varint(out, body.len() as u64);
    out.extend_from_slice(body);
}

fn node(graph: &mut Vec<u8>, op: &str, inputs: &[&str], output: &str) {
    let mut body = Vec::new();
    inputs.iter().for_each(|input| put(&mut body, NODE_INPUT, input.as_bytes()));
    put(&mut body, NODE_OUTPUT, output.as_bytes());
    // Named after what it gives, which no two nodes share
    put(&mut body, NODE_NAME, format!("{output}/{op}").as_bytes());
    put(&mut body, NODE_OP, op.as_bytes());
    put(graph, GRAPH_NODE, &body);
}

/// What: a graph with each HardSwish written out, and whether there was any. Why in place: ONNX wants a node after those it
/// takes from. [Claude Opus 5.6, 2026-12-24]
fn written_out(graph: &[u8]) -> Result<(Vec<u8>, bool)> {
    let mut out = Vec::with_capacity(graph.len() + 8192);
    let mut any = false;
    for field in fields(graph)? {
        let parts = if field.number == GRAPH_NODE { fields(field.body)? } else { Vec::new() };
        let text = |number| parts.iter().find(|part| part.number == number).and_then(|part| std::str::from_utf8(part.body).ok());
        if text(NODE_OP) != Some("HardSwish") {
            out.extend_from_slice(field.whole);
            continue;
        }
        let (Some(x), Some(y)) = (text(NODE_INPUT), text(NODE_OUTPUT)) else { bail!("a HardSwish with nothing in or out") };
        let [sixth, half, zero, one] = NUMBERS.map(|(name, _)| name);
        let step = |n: usize| format!("{y}/cubevision_{n}");
        node(&mut out, "Mul", &[x, sixth], &step(1));
        node(&mut out, "Add", &[&step(1), half], &step(2));
        node(&mut out, "Clip", &[&step(2), zero, one], &step(3));
        node(&mut out, "Mul", &[x, &step(3)], y);
        any = true;
    }
    if any {
        for (name, value) in NUMBERS {
            let mut body = Vec::new();
            // No dimensions: a single number, of type 1, which is a 32-bit float
            put_varint(&mut body, TENSOR_TYPE << 3);
            put_varint(&mut body, 1);
            put(&mut body, TENSOR_NAME, name.as_bytes());
            put(&mut body, TENSOR_RAW, &value.to_le_bytes());
            put(&mut out, GRAPH_INITIALIZER, &body);
        }
    }
    Ok((out, any))
}

/// An fp32 ONNX file with each HardSwish written out; the file as it is when it has none.
/// [Claude Opus 5.6, 2026-12-24]
pub fn without_hard_swish(model: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(model.len() + 8192);
    for field in fields(model)? {
        match (field.number == MODEL_GRAPH).then(|| written_out(field.body)).transpose()? {
            Some((graph, true)) => put(&mut out, MODEL_GRAPH, &graph),
            _ => out.extend_from_slice(field.whole),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(parts: &[(u64, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        parts.iter().for_each(|(number, body)| put(&mut out, *number, body));
        out
    }

    /// Breaks if a HardSwish stays in the file, its input or output is lost, or anything else of the file changes. That the
    /// answers stay the same is tried with the real models (tests/models.rs). [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_hard_swish_becomes_four_sums_and_the_rest_stays() {
        let conv = message(&[(NODE_INPUT, b"image"), (NODE_OUTPUT, b"a"), (NODE_OP, b"Conv")]);
        let swish = message(&[(NODE_INPUT, b"a"), (NODE_OUTPUT, b"b"), (NODE_NAME, b"s"), (NODE_OP, b"HardSwish")]);
        let weights = vec![7u8; 300];
        // Field 1, a number: the version of the format
        let version = [0x08, 0x0a];
        let file = |nodes: &[&Vec<u8>]| {
            let mut graph: Vec<(u64, &[u8])> = nodes.iter().map(|node| (GRAPH_NODE, node.as_slice())).collect();
            graph.push((GRAPH_INITIALIZER, &weights));
            [&version[..], &message(&[(MODEL_GRAPH, &message(&graph))])].concat()
        };
        assert_eq!(without_hard_swish(&file(&[&conv])).unwrap(), file(&[&conv]));

        let out = without_hard_swish(&file(&[&conv, &swish, &conv])).unwrap();
        assert_eq!(out[..2], version);
        let model = fields(&out).unwrap();
        let graph = fields(model[1].body).unwrap();
        let nodes: Vec<_> = graph.iter().filter(|field| field.number == GRAPH_NODE).map(|field| fields(field.body).unwrap()).collect();
        let texts = |node: &Vec<Field>, number| -> Vec<String> {
            node.iter().filter(|part| part.number == number).map(|part| String::from_utf8(part.body.to_vec()).unwrap()).collect()
        };
        let ops: Vec<String> = nodes.iter().flat_map(|node| texts(node, NODE_OP)).collect();
        assert_eq!(ops, ["Conv", "Mul", "Add", "Clip", "Mul", "Conv"]);
        assert_eq!((texts(&nodes[1], NODE_INPUT)[0].as_str(), texts(&nodes[4], NODE_INPUT)[0].as_str()), ("a", "a"));
        assert_eq!(texts(&nodes[4], NODE_OUTPUT), ["b"]);
        // The weights first, as they were, then the four numbers
        let numbers: Vec<_> = graph.iter().filter(|field| field.number == GRAPH_INITIALIZER).collect();
        assert_eq!((numbers.len(), numbers[0].body), (5, weights.as_slice()));
    }

    /// Breaks if a damaged file makes the program stop instead of giving an error. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_damaged_file_is_an_error() {
        let whole = message(&[(MODEL_GRAPH, &message(&[(GRAPH_NODE, &message(&[(NODE_OP, b"HardSwish")]))]))]);
        assert!(without_hard_swish(&whole).is_err(), "nothing in or out");
        (1..whole.len()).for_each(|length| assert!(without_hard_swish(&whole[..length]).is_err(), "{length}"));
        assert!(without_hard_swish(&[0xff; 11]).is_err());
        assert!(without_hard_swish(&[0x0b]).is_err());
    }
}
