// A round of candidates of a beam: their hashes, which of them were not met before, and which may enter the beam. One workgroup
// for each 64 sequences of one state. Scores are 32-bit here, so whatever comes near the beam's last is handed to the processor,
// which settles it with 64. [Claude Opus 5.6, 2026-12-25]

struct Ask {
    groups: u32,
    // The number of this round's first candidate, and of the reading's first: every number less than that is of a reading before
    base: u32,
    first: u32,
    // 1: a candidate must top the beam's last
    limit: u32,
    faces: u32,
    slice_cost: f32,
    weight: f32,
    keep: f32,
    most: f32,
    slack: f32,
}
struct Group { state: u32, sequence: u32, count: u32, over: f32 }
struct Face {
    cells: u32,
    garbage: f32,
    turns: vec4<f32>,
    // The sticker each cell shows for each of the four turns of the face, a byte each: a word a cell
    stickers: array<u32, 8>,
    logs: array<f32, 48>,
}
struct Out { count: atomic<u32>, none: array<u32, 3>, all: array<vec4<u32>> }

@group(0) @binding(0) var<uniform> ask: Ask;
// 54 stickers' sources a sequence, a byte each, and in the last byte how many slices it has
@group(0) @binding(1) var<storage, read> gather: array<array<u32, 14>>;
@group(0) @binding(2) var<storage, read> terms: array<vec2<u32>, 324>;
@group(0) @binding(3) var<storage, read> states: array<array<u32, 14>>;
@group(0) @binding(4) var<storage, read> groups: array<Group>;
@group(0) @binding(5) var<storage, read> faces: array<Face, 6>;
@group(0) @binding(6) var<storage, read_write> hashes: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> out: Out;

var<workgroup> state: array<u32, 54>;

fn load(group: Group, local: u32) {
    if local < 54u { state[local] = (states[group.state][local >> 2u] >> ((local & 3u) * 8u)) & 255u; }
}

@compute @workgroup_size(64)
fn hash(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    let group = groups[id.x];
    load(group, local);
    workgroupBarrier();
    if local >= group.count { return; }
    let s = group.sequence + local;
    var sum = vec2<u32>(0u, 0u);
    for (var w = 0u; w < 14u; w++) {
        let word = gather[s][w];
        for (var b = 0u; b < select(4u, 2u, w == 13u); b++) {
            sum += terms[(w * 4u + b) * 6u + state[(word >> (b * 8u)) & 255u]];
        }
    }
    hashes[ask.base - ask.first + id.x * 64u + local] = sum;
}

fn slot(sum: vec2<u32>) -> u32 {
    var x = sum.x ^ (sum.y * 0x9e3779b1u);
    x = (x ^ (x >> 15u)) * 0x85ebca6bu;
    return (x ^ (x >> 13u)) & (arrayLength(&table) - 1u);
}

// Of two alike the one with the lower number stays: the first in the processor's order
@compute @workgroup_size(64)
fn meet(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    if local >= groups[id.x].count { return; }
    let mine = ask.base + id.x * 64u + local;
    let sum = hashes[mine - ask.first];
    var at = slot(sum);
    loop {
        let there = atomicLoad(&table[at]);
        if there < ask.first {
            if atomicCompareExchangeWeak(&table[at], there, mine).exchanged { return; }
            continue;
        }
        if all(hashes[there - ask.first] == sum) {
            atomicMin(&table[at], mine);
            return;
        }
        at = (at + 1u) & (arrayLength(&table) - 1u);
    }
}

fn add(a: f32, b: f32) -> f32 {
    let high = max(a, b);
    return high + log(1.0 + exp(min(a, b) - high));
}

@compute @workgroup_size(64)
fn score(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    let group = groups[id.x];
    load(group, local);
    workgroupBarrier();
    if local >= group.count { return; }
    let mine = ask.base + id.x * 64u + local;
    let sum = hashes[mine - ask.first];
    var at = slot(sum);
    loop {
        let there = atomicLoad(&table[at]);
        if there == mine { break; }
        // Met before, by a candidate with a lower number
        if there >= ask.first && all(hashes[there - ask.first] == sum) { return; }
        at = (at + 1u) & (arrayLength(&table) - 1u);
    }
    let s = group.sequence + local;
    if ask.limit == 1u {
        // By how much it tops the beam's last, before the reading
        let over = group.over - ask.slice_cost * f32(gather[s][13] >> 24u) + ask.slack;
        if over + ask.most <= 0.0 { return; }
        var total = 0.0;
        for (var f = 0u; f < ask.faces; f++) {
            var sums = faces[f].turns;
            for (var c = 0u; c < faces[f].cells; c++) {
                let four = faces[f].stickers[c];
                for (var r = 0u; r < 4u; r++) {
                    let i = (four >> (r * 8u)) & 255u;
                    let source = (gather[s][i >> 2u] >> ((i & 3u) * 8u)) & 255u;
                    sums[r] += faces[f].logs[c * 6u + state[source]];
                }
            }
            total += add(max(max(sums.x, sums.y), max(sums.z, sums.w)) + ask.keep, faces[f].garbage);
        }
        if over + ask.weight * total <= 0.0 { return; }
    }
    out.all[atomicAdd(&out.count, 1u)] = vec4<u32>(mine - ask.base, sum, 0u);
}
