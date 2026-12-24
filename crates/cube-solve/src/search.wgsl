// The exhaustive search of `fewest.rs`, one per lane: each takes a beginning, goes through all that may follow it, and takes the
// next. What a lane had not finished when its steps ran out is kept for the next job.
// Why lanes that fetch their own work: beginnings differ a thousandfold in what follows them. [Claude Opus 5.6, 2026-12-25]

const FLIPS = 2048u;
const TWISTS = 2187u;
const DEEPEST = 16u;

struct Ask { count: u32, left: u32, steps: u32, lanes: u32 }
// `ended`: beginnings gone through to their end; the length is searched once that is all of them
struct Shared { next: atomic<u32>, ended: atomic<u32>, found: atomic<u32>, none: u32 }
struct Lane {
    // The beginning it is at, plus one; 0: none
    at: u32,
    depth: u32,
    // The next turn to try at each depth, a byte each
    turn: array<u32, 4>,
    // Twist, flip and slice in 12, 11 and 9 bits, along each axis
    cube: array<array<u32, 3>, DEEPEST>,
}

@group(0) @binding(0) var<uniform> ask: Ask;
@group(0) @binding(1) var<storage, read> far: array<u32>;
@group(0) @binding(2) var<storage, read> class_of: array<u32>;
@group(0) @binding(3) var<storage, read> twist_seen: array<u32>;
// 18 turns of each twist, then of each flip, then of each slice; then the turns as seen along each axis; then 18 turns of each
// order of the corners
@group(0) @binding(4) var<storage, read> turned: array<u32>;
// Four numbers each: the cube along the three axes, and the last turn made with the order of the corners above it
@group(0) @binding(5) var<storage, read> begin: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> lanes: array<Lane>;
@group(0) @binding(7) var<storage, read_write> shared_: Shared;
@group(0) @binding(8) var<storage, read_write> found: array<array<u32, 5>>;

fn distance(cube: u32) -> u32 {
    let kind = class_of[(cube >> 23u) * FLIPS + ((cube >> 12u) & 2047u)];
    let twist = twist_seen[(cube & 4095u) * 16u + (kind & 15u)];
    let place = (kind >> 4u) * TWISTS + twist;
    return (far[place >> 3u] >> ((place & 7u) * 4u)) & 15u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= ask.lanes { return; }
    var cube: array<array<u32, 3>, DEEPEST>;
    var turn: array<u32, DEEPEST>;
    var at = lanes[id.x].at;
    var depth = lanes[id.x].depth;
    if at != 0u {
        for (var d = 0u; d <= depth; d++) {
            cube[d] = lanes[id.x].cube[d];
            turn[d] = (lanes[id.x].turn[d >> 2u] >> ((d & 3u) * 8u)) & 255u;
        }
    }
    var last = 18u;
    if at != 0u { last = select(turn[max(depth, 1u) - 1u] - 1u, begin[at - 1u].w & 255u, depth == 0u); }
    var ended = 0u;
    for (var step = 0u; step < ask.steps; step++) {
        if at == 0u {
            let next = atomicAdd(&shared_.next, 1u);
            if next >= ask.count { break; }
            at = next + 1u;
            depth = 0u;
            cube[0] = array(begin[next].x, begin[next].y, begin[next].z);
            turn[0] = 0u;
            last = begin[next].w & 255u;
        }
        // The next turn that may follow the last one
        var m = turn[depth];
        let face = m / 3u;
        if m < 18u && last < 18u && (face == last / 3u || last / 3u == face + 3u) {
            m = face * 3u + 3u;
            turn[depth] = m;
            // The one after it is another face, and may be the wrong side of the pair as well
            continue;
        }
        if m >= 18u {
            if depth == 0u { at = 0u; ended++; continue; }
            depth--;
            last = select(turn[max(depth, 1u) - 1u] - 1u, begin[at - 1u].w & 255u, depth == 0u);
            continue;
        }
        let left = ask.left - depth - 1u;
        var next: array<u32, 3>;
        var short = 0u;
        var all = true;
        for (var axis = 0u; axis < 3u; axis++) {
            let seen = turned[(TWISTS + FLIPS + 495u + axis) * 18u + m];
            let c = cube[depth][axis];
            let to = turned[(c & 4095u) * 18u + seen]
                | (turned[(TWISTS + ((c >> 12u) & 2047u)) * 18u + seen] << 12u)
                | (turned[(TWISTS + FLIPS + (c >> 23u)) * 18u + seen] << 23u);
            next[axis] = to;
            let d = distance(to);
            if d > left { short = d - left; break; }
            all = all && d == left;
        }
        if short == 0u && all && left != 0u { short = 1u; }
        if short >= 2u { turn[depth] = m - m % 3u + 3u; continue; }
        turn[depth] = m + 1u;
        if short == 1u { continue; }
        if left == 0u {
            // Thousands of cubes are done along all three axes and not solved: the corners tell nearly all of them
            var corners = begin[at - 1u].w >> 8u;
            for (var d = 0u; d <= depth; d++) { corners = turned[(TWISTS + FLIPS + 498u + corners) * 18u + turn[d] - 1u]; }
            if corners != 0u { continue; }
            let slot = atomicAdd(&shared_.found, 1u);
            if slot >= arrayLength(&found) {
                // No room left in this job: the same turn is tried again in the next one, so none is lost
                turn[depth] = m;
                break;
            }
            var way = array<u32, 5>(at - 1u, 0u, 0u, 0u, 0u);
            for (var d = 0u; d <= depth; d++) { way[1u + (d >> 2u)] |= (turn[d] - 1u) << ((d & 3u) * 8u); }
            found[slot] = way;
            continue;
        }
        depth++;
        cube[depth] = next;
        turn[depth] = 0u;
        last = m;
    }
    if ended > 0u { atomicAdd(&shared_.ended, ended); }
    lanes[id.x].at = at;
    if at == 0u { return; }
    lanes[id.x].depth = depth;
    var packed = array<u32, 4>(0u, 0u, 0u, 0u);
    for (var d = 0u; d <= depth; d++) {
        lanes[id.x].cube[d] = cube[d];
        packed[d >> 2u] |= turn[d] << ((d & 3u) * 8u);
    }
    lanes[id.x].turn = packed;
}
