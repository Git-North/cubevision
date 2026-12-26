//! A backup of all solves in one file of our own. It needs nothing of the database to be read, finds out by itself when a part
//! of it is damaged, and carries spare blocks from which damaged ones are worked out again.
//!
//! The file, all numbers little-endian:
//!
//! ```text
//! header | first half of the blocks | header | second half | header
//! header, 64 bytes: "CUBESOLV", version u16, 0 u16, block size u32, data blocks u32, spare blocks u32, length u64, CRC-32 u32
//!                   of the content, solves u32, zeros, CRC-32 u32 of the 60 bytes before
//! block:            its bytes, then the CRC-32 u32 of its number (u32) and those bytes
//! content:          for each column: column u8, method u8 (0 as it is, 1 deflate), length u32, length in the file u32, CRC-32 u32
//!                   of the column, its bytes
//! ```
//!
//! Why the header three times: a small file has most of its blocks near its ends, and with both ends gone nothing said where the
//! others are. Why by column: values of a kind compress better together. [Claude Opus 5.6, 2026-12-25]

use std::fmt;

use miniz_oxide::deflate::core::{
    CompressionStrategy, CompressorOxide, TDEFLFlush, TDEFLStatus, compress, create_comp_flags_from_zip_params,
};
use miniz_oxide::inflate::decompress_to_vec_with_limit;
use reed_solomon_simd::{ReedSolomonEncoder, decode as recover, encode as spares};

use crate::solve::{How, Solve};

const MAGIC: &[u8; 8] = b"CUBESOLV";
const VERSION: u16 = 1;
const HEADER: usize = 64;
/// Bytes of a block, without its checksum
pub const BLOCK: usize = 1024;
/// Spare blocks at the least, unless none are asked for: a share of a small file would be one or two, and disks lose 4 KB at once
const LEAST: usize = 8;
/// More than any column of a file that can be made: a damaged length must not ask for all the memory
const LONGEST: usize = 1 << 30;

/// Why a backup gives no solves
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unread {
    /// Nothing in it says that it is a backup
    NotOne,
    /// Made by a newer cubevision
    Newer(u16),
    /// More blocks are damaged than there are spare ones
    TooMuch { damaged: usize, spare: usize },
}

impl fmt::Display for Unread {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Unread::NotOne => write!(f, "it isn't a backup of solves, or its start, middle and end are all damaged"),
            Unread::Newer(version) => write!(f, "a newer cubevision made it (format {version})"),
            Unread::TooMuch { damaged, spare } => {
                write!(f, "{damaged} of its blocks are damaged, and its repair data can only repair {spare}")
            }
        }
    }
}

impl std::error::Error for Unread {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Header {
    data: usize,
    spare: usize,
    length: usize,
    crc: u32,
    solves: usize,
}

impl Header {
    fn write(&self) -> [u8; HEADER] {
        let mut out = [0; HEADER];
        let fields = [
            &MAGIC[..],
            &VERSION.to_le_bytes(),
            &[0, 0],
            &(BLOCK as u32).to_le_bytes(),
            &(self.data as u32).to_le_bytes(),
            &(self.spare as u32).to_le_bytes(),
            &(self.length as u64).to_le_bytes(),
            &self.crc.to_le_bytes(),
            &(self.solves as u32).to_le_bytes(),
        ]
        .concat();
        out[..fields.len()].copy_from_slice(&fields);
        let crc = crc32fast::hash(&out[..HEADER - 4]);
        out[HEADER - 4..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// The header these bytes start with; None when they are none, or a damaged one. [Claude Opus 5.6, 2026-12-25]
    fn read(bytes: &[u8]) -> Option<Result<Header, Unread>> {
        let bytes = bytes.get(..HEADER)?;
        if !bytes.starts_with(MAGIC) || crc32fast::hash(&bytes[..HEADER - 4]) != u32_at(bytes, HEADER - 4) {
            return None;
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != VERSION {
            return Some(Err(Unread::Newer(version)));
        }
        let header = Header {
            data: u32_at(bytes, 16) as usize,
            spare: u32_at(bytes, 20) as usize,
            length: u64::from_le_bytes(bytes[24..32].try_into().expect("8 bytes")) as usize,
            crc: u32_at(bytes, 32),
            solves: u32_at(bytes, 36) as usize,
        };
        let fits = u32_at(bytes, 12) as usize == BLOCK && header.data == header.length.div_ceil(BLOCK).max(1);
        fits.then_some(Ok(header))
    }

    /// Where a block begins in the file
    fn place(&self, block: usize) -> usize {
        let headers = if block < (self.data + self.spare) / 2 { 1 } else { 2 };
        headers * HEADER + block * (BLOCK + 4)
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

/// A block's checksum. Its number is in it, so that two blocks that changed places are found. [Claude Opus 5.6, 2026-12-25]
fn block_crc(number: usize, block: &[u8]) -> u32 {
    let mut crc = crc32fast::Hasher::new();
    crc.update(&(number as u32).to_le_bytes());
    crc.update(block);
    crc.finalize()
}

/// What: how many spare blocks a file gets for a share in percent: that share of its blocks, 8 at the least, the most the
/// package can make at the most, and none for 0. Why a search for the most: which counts it takes depends on both of them, but a
/// count it takes is never above one it does not. [Claude Opus 5.6, 2026-12-25]
fn spare_blocks(data: usize, percent: f64) -> usize {
    if percent.is_nan() || percent <= 0.0 {
        return 0;
    }
    let wanted = (data as f64 * percent / 100.0).ceil().min(65_536.0) as usize;
    let wanted = wanted.max(LEAST);
    if ReedSolomonEncoder::supports(data, wanted) {
        return wanted;
    }
    let (mut can, mut cannot) = (0, wanted);
    while cannot - can > 1 {
        let middle = usize::midpoint(can, cannot);
        if ReedSolomonEncoder::supports(data, middle) { can = middle } else { cannot = middle }
    }
    can
}

/// The bytes as raw deflate. `strategy`: with the search for repeats, or Huffman's codes alone. [Claude Opus 5.6, 2026-12-25]
fn squeezed(bytes: &[u8], strategy: CompressionStrategy) -> Vec<u8> {
    // The window's size below 0 asks for deflate without zlib's own header and sum: the columns have theirs
    let mut state = CompressorOxide::new(create_comp_flags_from_zip_params(9, -15, strategy as i32));
    let (mut out, mut read, mut written) = (vec![0; bytes.len() / 2 + 64], 0, 0);
    loop {
        let (status, took, gave) = compress(&mut state, &bytes[read..], &mut out[written..], TDEFLFlush::Finish);
        (read, written) = (read + took, written + gave);
        match status {
            TDEFLStatus::Done => break,
            TDEFLStatus::Okay => out.resize(out.len() * 2, 0),
            // It only fails when it is called wrongly
            _ => unreachable!("deflate failed: {status:?}"),
        }
    }
    out.truncate(written);
    out
}

/// What: a column in the file, in the shortest of its three forms. Why all are tried: the turns have no repeats worth a pointer
/// to them, and Huffman's codes alone are shorter there; the other columns are mostly repeats. [Claude Opus 5.6, 2026-12-25]
fn put_column(out: &mut Vec<u8>, number: usize, column: &[u8]) {
    let forms = [CompressionStrategy::HuffmanOnly, CompressionStrategy::Default].map(|strategy| squeezed(column, strategy));
    let short = forms.into_iter().min_by_key(Vec::len).filter(|short| short.len() < column.len());
    let (method, bytes) = short.as_deref().map_or((0, column), |short| (1, short));
    out.extend([number as u8, method]);
    out.extend((column.len() as u32).to_le_bytes());
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(crc32fast::hash(column).to_le_bytes());
    out.extend(bytes);
}

/// The next column of the content; None: it is not what `put_column` wrote. [Claude Opus 5.6, 2026-12-25]
fn take_column(content: &mut &[u8], number: usize) -> Option<Vec<u8>> {
    let (head, rest) = content.split_at_checked(14)?;
    let (length, packed, crc) = (u32_at(head, 2) as usize, u32_at(head, 6) as usize, u32_at(head, 10));
    let (bytes, rest) = rest.split_at_checked(packed)?;
    *content = rest;
    let column = match head[1] {
        0 => bytes.to_vec(),
        1 if length <= LONGEST => decompress_to_vec_with_limit(bytes, length).ok()?,
        _ => return None,
    };
    (head[0] == number as u8 && column.len() == length && crc32fast::hash(&column) == crc).then_some(column)
}

/// A number in as many bytes as it needs, seven bits in each (LEB128). [Claude Opus 5.6, 2026-12-25]
fn put_number(out: &mut Vec<u8>, mut number: u64) {
    while number >= 0x80 {
        out.push(number as u8 | 0x80);
        number >>= 7;
    }
    out.push(number as u8);
}

fn numbers(bytes: &[u8]) -> Option<Vec<u64>> {
    let (mut out, mut number, mut shift) = (Vec::new(), 0u64, 0);
    for b in bytes {
        number |= u64::from(b & 0x7f).checked_shl(shift).filter(|_| shift < 64)?;
        shift += 7;
        if b & 0x80 == 0 {
            out.push(std::mem::take(&mut number));
            shift = 0;
        }
    }
    (shift == 0).then_some(out)
}

/// The columns, one solve after the other in each. Moments as the time since the solve before, below 0 folded in (zigzag).
/// [Claude Opus 5.6, 2026-12-25]
fn columns(solves: &[Solve]) -> [Vec<u8>; 8] {
    let mut out: [Vec<u8>; 8] = Default::default();
    let mut before = 0;
    for solve in solves {
        out[0].extend(&solve.id.to_le_bytes()[..6]);
        let since = solve.at.wrapping_sub(std::mem::replace(&mut before, solve.at));
        put_number(&mut out[1], ((since << 1) ^ (since >> 63)) as u64);
        put_number(&mut out[2], u64::from(solve.ms));
        put_number(&mut out[3], u64::from(solve.rate));
        out[4].push(solve.how as u8);
        for (column, text) in [(5, &solve.scramble), (6, &solve.turns), (7, &solve.frames)] {
            out[column].extend(text.as_bytes());
            out[column].push(b'\n');
        }
    }
    out
}

fn solves_of(mut content: &[u8], count: usize) -> Option<Vec<Solve>> {
    let columns: Vec<Vec<u8>> = (0..8).map(|number| take_column(&mut content, number)).collect::<Option<_>>()?;
    let ids: Vec<u64> = columns[0].chunks(6).map(|id| id.iter().rev().fold(0, |all, b| all << 8 | u64::from(*b))).collect();
    let [at, ms, rate] = [1, 2, 3].map(|column| numbers(&columns[column]));
    let (at, ms, rate) = (at?, ms?, rate?);
    let texts = |column: usize| -> Option<Vec<&str>> {
        let text = std::str::from_utf8(&columns[column]).ok()?;
        Some(text.strip_suffix('\n').map_or_else(Vec::new, |text| text.split('\n').collect()))
    };
    let (scrambles, turns, frames) = (texts(5)?, texts(6)?, texts(7)?);
    let lengths = [ids.len(), at.len(), ms.len(), rate.len(), columns[4].len(), scrambles.len(), turns.len(), frames.len()];
    if !content.is_empty() || lengths != [count; 8] {
        return None;
    }
    let mut moment = 0i64;
    (0..count)
        .map(|i| {
            moment = moment.wrapping_add((at[i] >> 1) as i64 ^ -((at[i] & 1) as i64));
            let solve = Solve {
                id: ids[i],
                at: moment,
                ms: u32::try_from(ms[i]).ok()?,
                rate: u32::try_from(rate[i]).ok()?,
                how: How::ALL.into_iter().find(|how| *how as u8 == columns[4][i])?,
                scramble: scrambles[i].to_owned(),
                turns: turns[i].to_owned(),
                frames: frames[i].to_owned(),
            };
            solve.check().ok().map(|()| solve)
        })
        .collect()
}

/// What: the file for these solves, with repair data of `percent` of its size. [Claude Opus 5.6, 2026-12-25]
pub fn encode(solves: &[Solve], percent: f64) -> Vec<u8> {
    let mut content = Vec::new();
    for (number, column) in columns(solves).iter().enumerate() {
        put_column(&mut content, number, column);
    }
    let data = content.len().div_ceil(BLOCK).max(1);
    let spare = spare_blocks(data, percent);
    let header = Header { data, spare, length: content.len(), crc: crc32fast::hash(&content), solves: solves.len() };
    content.resize(data * BLOCK, 0);
    let blocks: Vec<&[u8]> = content.chunks(BLOCK).collect();
    // Only fails for counts it does not take, and `spare_blocks` asked
    let made = if spare == 0 { Vec::new() } else { spares(data, spare, &blocks).expect("counts the package takes") };
    let mut out = header.write().to_vec();
    for (number, block) in blocks.into_iter().chain(made.iter().map(Vec::as_slice)).enumerate() {
        if number == (data + spare) / 2 {
            out.extend(header.write());
        }
        out.extend(block);
        out.extend(block_crc(number, block).to_le_bytes());
    }
    out.extend(header.write());
    out
}

/// What a backup gave
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    pub solves: Vec<Solve>,
    /// Blocks that were damaged, the spare ones too
    pub damaged: usize,
}

fn header_of(file: &[u8]) -> Result<Header, Unread> {
    let starts = file.windows(MAGIC.len()).enumerate().filter(|(_, bytes)| bytes == MAGIC);
    starts.into_iter().find_map(|(at, _)| Header::read(&file[at..])).unwrap_or(Err(Unread::NotOne))
}

/// What: the solves of a file, its damaged blocks worked out again where the spare ones allow it. Never solves that differ from
/// those written: what comes out is held against the checksum of the whole. [Claude Opus 5.6, 2026-12-25]
pub fn decode(file: &[u8]) -> Result<Read, Unread> {
    let header = header_of(file)?;
    let block = |number: usize| {
        let place = header.place(number);
        let bytes = file.get(place..place + BLOCK + 4)?;
        (block_crc(number, &bytes[..BLOCK]) == u32_at(bytes, BLOCK)).then_some((number, &bytes[..BLOCK]))
    };
    let data: Vec<_> = (0..header.data).filter_map(block).collect();
    let spare: Vec<_> = (header.data..header.data + header.spare).filter_map(block).collect();
    let damaged = header.data + header.spare - data.len() - spare.len();
    let too_much = Unread::TooMuch { damaged, spare: header.spare };
    if damaged > header.spare {
        return Err(too_much);
    }
    let mut content = vec![0; header.data * BLOCK];
    let mut put = |number: usize, bytes: &[u8]| content[number * BLOCK..][..BLOCK].copy_from_slice(bytes);
    data.iter().for_each(|(number, bytes)| put(*number, bytes));
    if data.len() < header.data {
        let spare = spare.into_iter().map(|(number, bytes)| (number - header.data, bytes));
        let found = recover(header.data, header.spare, data.iter().copied(), spare).map_err(|_| too_much.clone())?;
        found.iter().for_each(|(number, bytes)| put(*number, bytes));
    }
    content.truncate(header.length);
    let whole = crc32fast::hash(&content) == header.crc;
    let solves = whole.then(|| solves_of(&content, header.solves)).flatten().ok_or(too_much)?;
    Ok(Read { solves, damaged })
}

/// What a backup can take, told without reading it whole
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    pub solves: usize,
    /// Blocks of data, which the share is of
    pub blocks: usize,
    /// Bytes that can be repaired, when they are next to each other
    pub bytes: usize,
    /// The share of repair data it really has, percent
    pub percent: f64,
}

impl Strength {
    /// The share a backup of as many blocks would get when `percent` are asked for. [Claude Opus 5.6, 2026-12-25]
    pub fn possible(&self, percent: f64) -> f64 {
        spare_blocks(self.blocks, percent) as f64 * 100.0 / self.blocks as f64
    }
}

/// [Claude Opus 5.6, 2026-12-25]
pub fn strength(file: &[u8]) -> Result<Strength, Unread> {
    let header = header_of(file)?;
    // Damage that starts inside a block spoils one more than its length
    let bytes = header.spare.saturating_sub(1) * BLOCK;
    Ok(Strength { solves: header.solves, blocks: header.data, bytes, percent: header.spare as f64 * 100.0 / header.data as f64 })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::solve::{Parts, TURNS};

    /// Solves as cubers turn: about 55 turns, 3 to 12 pictures apart, now and then a pause. [Claude Opus 5.6, 2026-12-25]
    pub(crate) fn made(count: usize) -> Vec<Solve> {
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut next = move |below: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % below
        };
        let one = |i: usize| {
            let scramble: Vec<&str> = (0..20).map(|_| TURNS[next(18) as usize]).collect();
            let mut ms = 0.0;
            let turns: Vec<(&str, f64)> = (0..45 + next(20))
                .map(|_| {
                    ms += (3 + next(9) + if next(12) == 0 { 40 } else { 0 }) as f64 * 1000.0 / 30.0;
                    (TURNS[next(18) as usize], ms)
                })
                .collect();
            let at = 1_798_000_000 + i as i64 * 60 + next(50) as i64;
            let parts = Parts { at, ms, fps: 30.0, how: How::ALL[i % 3], scramble: &scramble.join(" "), turns: &turns };
            Solve { id: next(1 << 31) << 16 | i as u64, ..Solve::new(&parts).unwrap() }
        };
        (0..count).map(one).collect()
    }

    /// Breaks if a backup does not give back what was put in, whatever its size and its share of repair data. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn what_goes_in_comes_out() {
        for count in [0, 1, 2, 100, 3000] {
            let solves = made(count);
            for percent in [0.0, 0.1, 10.0, 12.5, 75.0, 1000.0] {
                let file = encode(&solves, percent);
                assert_eq!(decode(&file), Ok(Read { solves: solves.clone(), damaged: 0 }), "{count} at {percent} %");
                let strength = strength(&file).unwrap();
                assert!(strength.solves == count && (strength.percent >= percent || percent == 0.0), "{strength:?}");
            }
        }
        // Moments before 1970, in no order, and an id of all its bits
        let mut odd = made(3);
        (odd[0].at, odd[1].at, odd[2].at, odd[0].id) = (i64::MAX, i64::MIN, -5, (1 << 48) - 1);
        assert_eq!(decode(&encode(&odd, 10.0)).unwrap().solves, odd);
    }

    /// Breaks if a changed bit is not noticed or not repaired, wherever it is; without repair data it must be noticed.
    /// [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_changed_bit_is_found_and_repaired() {
        let solves = made(20);
        let (file, bare) = (encode(&solves, 10.0), encode(&solves, 0.0));
        for at in 0..file.len() {
            let mut spoilt = file.clone();
            spoilt[at] ^= 1 << (at % 8);
            assert_eq!(decode(&spoilt).map(|read| read.solves).as_ref(), Ok(&solves), "bit {at}");
        }
        for at in 0..bare.len() {
            let mut spoilt = bare.clone();
            spoilt[at] ^= 1 << (at % 8);
            assert!(
                decode(&spoilt).is_ok_and(|read| read.solves == solves)
                    || matches!(decode(&spoilt), Err(Unread::TooMuch { damaged: 1, .. }))
            );
        }
    }

    fn wiped(file: &[u8], pieces: &[usize]) -> Vec<u8> {
        let mut out = file.to_vec();
        for &at in pieces {
            let end = (at + 4096).min(out.len());
            out[at..end].fill(0);
        }
        out
    }

    /// Breaks if a lost page of a disk, 4 KB, or two of them, or both ends of the file take solves with them. Both sizes, as a
    /// small file is nearly all ends. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn lost_pages_are_repaired() {
        for count in [1, 100, 3000] {
            let solves = made(count);
            let file = encode(&solves, 10.0);
            let last = file.len() - 4096;
            let is_whole = |spoilt: Vec<u8>, what: &str| {
                let read = decode(&spoilt);
                assert!(read.as_ref().is_ok_and(|read| read.solves == solves), "{count}: {what}: {:?}", read.err());
            };
            for at in (0..=last).step_by(1500) {
                is_whole(wiped(&file, &[at]), "one");
            }
            is_whole(wiped(&file, &[0, last]), "both ends");
            // On the disk's own pages two spoil ten blocks at the most
            if count > 1000 {
                is_whole(wiped(&file, &[4096, 4096 * 9]), "two");
            }
            // Cut short, as by a full disk or a copy that stopped
            for cut in [1, 64, 1000, 4096, 7 * (BLOCK + 4)] {
                is_whole(file[..file.len() - cut].to_vec(), "cut short");
            }
        }
    }

    /// Breaks if a file with one damaged block too many gives solves all the same, or one with just as many as it can take does
    /// not. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn one_block_too_many_is_refused() {
        let solves = made(3000);
        let file = encode(&solves, 10.0);
        let header = header_of(&file).unwrap();
        assert!(header.spare > 20 && header.data > 200, "{header:?}");
        let mut spoilt = file.clone();
        for number in 0..header.spare {
            spoilt[header.place(number * 3) + 5] ^= 0xff;
        }
        assert_eq!(decode(&spoilt), Ok(Read { solves, damaged: header.spare }));
        spoilt[header.place(header.data + 1)] ^= 1;
        assert_eq!(decode(&spoilt), Err(Unread::TooMuch { damaged: header.spare + 1, spare: header.spare }));
    }

    /// Breaks if repair data of 75 % does not bring back a file of which more than 40 % is gone, or the shares typed give another
    /// number of spare blocks than told. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn the_share_asked_for_is_the_share_made() {
        let solves = made(3000);
        let file = encode(&solves, 75.0);
        let mut spoilt = file.clone();
        let from = file.len() / 5;
        spoilt[from..from + file.len() * 42 / 100].fill(0xAA);
        assert_eq!(decode(&spoilt).unwrap().solves, solves);
        for (data, percent, spare) in [
            (100, 0.0, 0),
            (100, 0.1, 8),
            (100, 10.0, 10),
            (100, 12.5, 13),
            (100, 40.0, 40),
            (100, 75.0, 75),
            (100, 1000.0, 1000),
            (1, 10.0, 8),
            (100, f64::NAN, 0),
            (100, -1.0, 0),
        ] {
            assert_eq!(spare_blocks(data, percent), spare, "{data} at {percent}");
        }
        // Past what the package can make: the most it can
        for data in [1, 100, 3000, 40_000] {
            let most = spare_blocks(data, 1e12);
            let strength = Strength { solves: 1, blocks: data, bytes: 0, percent: 0.0 };
            assert!(strength.possible(1e12) == strength.possible(1e9) && strength.possible(0.0) == 0.0);
            assert!(ReedSolomonEncoder::supports(data, most) && !ReedSolomonEncoder::supports(data, most + 1), "{data}: {most}");
        }
    }

    /// Breaks if a file that is no backup, or one of a later cubevision, is read as one or taken for a damaged one, or a header
    /// that asks for more than there is stops the program. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn what_is_no_backup_is_told() {
        for none in [&b""[..], b"CUBESOLV", b"CUBESOLV and then something else that is long enough to be a header, all of its bytes."] {
            assert_eq!(decode(none), Err(Unread::NotOne));
        }
        let seal = |mut header: [u8; HEADER]| {
            let crc = crc32fast::hash(&header[..60]);
            header[60..].copy_from_slice(&crc.to_le_bytes());
            header
        };
        let good = Header { data: 1, spare: 0, length: 5, crc: 0, solves: 1 }.write();
        let mut newer = good;
        newer[8] = 2;
        assert_eq!(decode(&seal(newer)), Err(Unread::Newer(2)));
        assert_eq!(decode(&good), Err(Unread::TooMuch { damaged: 1, spare: 0 }));
        let mut blocks = good;
        blocks[12] = 9;
        assert_eq!(decode(&seal(blocks)), Err(Unread::NotOne));
        for told in [Unread::NotOne, Unread::Newer(2), Unread::TooMuch { damaged: 9, spare: 8 }] {
            assert!(told.to_string().len() > 20);
        }
        // Columns that lie about themselves
        assert_eq!(take_column(&mut &[0u8, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0][..], 0), None);
        assert_eq!((numbers(&[0x80]), numbers(&[0xff; 12])), (None, None));
    }
}
