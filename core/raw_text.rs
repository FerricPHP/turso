//! TEXT values whose bytes are not UTF-8.
//!
//! SQLite stores any bytes as TEXT, a `str` holds only UTF-8. An embedder that
//! has to read and write such values calls [enable]. A text in a register is then
//! in an escaped form: a byte that is not part of a character is the character
//! U+F0000 + byte (U+F0080 to U+F00FF), and a character of the text that is in
//! U+F0080..=U+F0100 has U+F0100 before it. A text without such bytes and
//! characters, which is nearly every text, is the same in both forms.
//!
//! The cells of a b-tree hold the bytes as SQLite stores them. The b-tree cursor
//! is the border: `fill_cell_payload` writes the bytes, `CursorTrait::record` and
//! the decoding of a column into a register give the escaped form, and the
//! comparisons with a cell, like all others, order texts by their bytes. The
//! rows that MVCC keeps in memory hold the escaped form.

use crate::storage::sqlite3_ondisk::{read_varint, write_varint};
use crate::types::get_serial_type_size;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as Memory};

static ENABLED: AtomicBool = AtomicBool::new(false);

const FIRST_BYTE: char = '\u{F0080}';
const LAST_BYTE: char = '\u{F00FF}';
const LITERAL: char = '\u{F0100}';

/// Has all databases of the process take any bytes as TEXT, in the escaped form
/// of this module. Without it a text that is not UTF-8 is an error.
pub fn enable() {
    ENABLED.store(true, Memory::Relaxed);
}

#[inline(always)]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if tests::ENABLED_HERE.get() {
        return true;
    }
    ENABLED.load(Memory::Relaxed)
}

/// Whether all of `bytes` are ASCII. It looks at many bytes of a long text in one step.
pub fn is_ascii(bytes: &[u8]) -> bool {
    crate::types::is_ascii(bytes)
}

/// Whether `bytes` have a character in U+F0080..=U+F0100, which only a text with
/// something to escape, or its escaped form, has.
#[inline]
pub fn has_escapes(bytes: &[u8]) -> bool {
    memchr::memchr_iter(0xF3, bytes).any(|at| is_escape(&bytes[at..]))
}

/// Whether the character that `bytes` begin with is in U+F0080..=U+F0100.
#[inline]
fn is_escape(bytes: &[u8]) -> bool {
    matches!(
        bytes,
        [0xF3, 0xB0, 0x82 | 0x83, ..] | [0xF3, 0xB0, 0x84, 0x80, ..]
    )
}

/// The escaped form of the text that has these `bytes`.
pub fn encode(bytes: &[u8]) -> Cow<'_, str> {
    if let Some(text) = crate::types::validate_utf8(bytes) {
        if !has_escapes(bytes) {
            return Cow::Borrowed(text);
        }
    }
    let mut text = String::with_capacity(bytes.len() + bytes.len() / 2);
    for chunk in bytes.utf8_chunks() {
        for c in chunk.valid().chars() {
            if (FIRST_BYTE..=LITERAL).contains(&c) {
                text.push(LITERAL);
            }
            text.push(c);
        }
        for &byte in chunk.invalid() {
            text.extend(char::from_u32(0xF_0000 + u32::from(byte)));
        }
    }
    Cow::Owned(text)
}

/// The bytes of the text that has the escaped form `text`.
pub fn decode(text: &str) -> Cow<'_, [u8]> {
    if !has_escapes(text.as_bytes()) {
        return Cow::Borrowed(text.as_bytes());
    }
    let mut bytes = Vec::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        let c = match c {
            FIRST_BYTE..=LAST_BYTE => {
                bytes.push((c as u32 & 0xFF) as u8);
                continue;
            }
            LITERAL => chars.next().unwrap_or(c),
            _ => c,
        };
        bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
    }
    Cow::Owned(bytes)
}

/// The bytes of the text `text` of a register.
#[inline]
pub(crate) fn bytes_of(text: &str) -> Cow<'_, [u8]> {
    if enabled() {
        decode(text)
    } else {
        Cow::Borrowed(text.as_bytes())
    }
}

/// Orders two texts by their bytes.
#[inline]
pub(crate) fn compare(lhs: &str, rhs: &str) -> Ordering {
    if !enabled() {
        return lhs.cmp(rhs);
    }
    let (a, b) = (lhs.as_bytes(), rhs.as_bytes());
    let at = common_prefix(a, b);
    match (a.get(at), b.get(at)) {
        // Before an ASCII character no other begins in one of the texts.
        (Some(x), Some(y)) if (x | y) & 0x80 == 0 => x.cmp(y),
        (Some(_), Some(_)) => compare_characters(lhs, rhs, at),
        _ => a.len().cmp(&b.len()),
    }
}

/// How many bytes are the same at the start of `a` and `b`.
#[inline]
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    const WORD: usize = size_of::<u64>();
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let mut at = 0;
    for (x, y) in a.chunks_exact(WORD).zip(b.chunks_exact(WORD)) {
        let x = u64::from_le_bytes(x.try_into().unwrap());
        let y = u64::from_le_bytes(y.try_into().unwrap());
        if x != y {
            return at + ((x ^ y).trailing_zeros() / 8) as usize;
        }
        at += WORD;
    }
    while at < len && a[at] == b[at] {
        at += 1;
    }
    at
}

/// [compare] for texts that differ first in the character with the byte `at`.
#[cold]
#[inline(never)]
fn compare_characters(lhs: &str, rhs: &str, at: usize) -> Ordering {
    let (a, b) = (lhs.as_bytes(), rhs.as_bytes());
    // The bytes before are the same, so the character begins at one place.
    let start = (0..=at)
        .rev()
        .find(|&i| lhs.is_char_boundary(i))
        .unwrap_or(0);
    if is_escape(&a[start..]) || is_escape(&b[start..]) {
        return decode(lhs).cmp(&decode(rhs));
    }
    a[at].cmp(&b[at])
}

/// The bytes of both texts, for an order of its own, if one has escapes.
#[cold]
#[inline(never)]
pub(crate) fn decode_both<'a>(lhs: &'a str, rhs: &'a str) -> Option<[Cow<'a, [u8]>; 2]> {
    let escapes = has_escapes(lhs.as_bytes()) || has_escapes(rhs.as_bytes());
    escapes.then(|| [decode(lhs), decode(rhs)])
}

/// The record `payload` of a register as a cell holds it, if that is another one.
#[inline]
pub(crate) fn stored_record(payload: &[u8]) -> Option<Vec<u8>> {
    if !enabled() || !has_escapes(payload) {
        return None;
    }
    convert_record(payload, |text| {
        let text = has_escapes(text).then(|| std::str::from_utf8(text).ok())??;
        Some(decode(text).into_owned())
    })
}

/// The record `payload` of a cell as a register holds it, if that is another one.
#[inline]
pub(crate) fn shown_record(payload: &[u8]) -> Option<Vec<u8>> {
    if !enabled() || payload.is_ascii() {
        return None;
    }
    convert_record(payload, |text| match encode(text) {
        Cow::Borrowed(_) => None,
        Cow::Owned(text) => Some(text.into_bytes()),
    })
}

/// `payload` with what `convert` gives for its texts. None if it gives nothing,
/// and for a corrupt record, which stays as it is: who reads it gives the error.
fn convert_record(payload: &[u8], convert: impl Fn(&[u8]) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
    let (header_size, mut at) = read_varint(payload).ok()?;
    let header_size = usize::try_from(header_size).ok()?;
    let header = payload.get(..header_size)?;
    let (mut types, mut data) = (Vec::new(), Vec::new());
    let mut pos = header_size;
    // Up to where the values are in `data`.
    let mut copied = header_size;
    while at < header_size {
        let (mut serial_type, len) = read_varint(&header[at..]).ok()?;
        at += len;
        let size = get_serial_type_size(serial_type).ok()?;
        let value = payload.get(pos..pos.checked_add(size)?)?;
        if serial_type >= 13 && serial_type & 1 == 1 {
            if let Some(text) = convert(value) {
                data.extend_from_slice(&payload[copied..pos]);
                data.extend_from_slice(&text);
                copied = pos + size;
                serial_type = text.len() as u64 * 2 + 13;
            }
        }
        pos += size;
        push_varint(&mut types, serial_type);
    }
    if copied == header_size {
        return None;
    }
    data.extend_from_slice(&payload[copied..]);
    // The size of the header counts its own bytes.
    let mut size = types.len() + 1;
    while varint_len(size as u64) + types.len() != size {
        size = varint_len(size as u64) + types.len();
    }
    let mut record = Vec::with_capacity(size + data.len());
    push_varint(&mut record, size as u64);
    record.extend_from_slice(&types);
    record.extend_from_slice(&data);
    Some(record)
}

fn push_varint(out: &mut Vec<u8>, value: u64) {
    let mut buf = [0; 9];
    let len = write_varint(&mut buf, value);
    out.extend_from_slice(&buf[..len]);
}

fn varint_len(value: u64) -> usize {
    write_varint(&mut [0; 9], value)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::types::{ImmutableRecord, Value};
    use std::cell::Cell;

    thread_local! {
        /// [enable] for the thread of one test.
        pub(crate) static ENABLED_HERE: Cell<bool> = const { Cell::new(false) };
    }

    /// Texts of all kinds: ASCII, UTF-8, other bytes, the characters that stand
    /// for them, and some that begin like those or like each other.
    pub(crate) const TEXTS: [&[u8]; 16] = [
        b"",
        b"plain",
        b"plain text of more than one word",
        "caf\u{e9} \u{1f680}".as_bytes(),
        b"caf\xe9",
        b"caf\x80",
        b"caf\xc3",
        b"\xff\xf3\xb0",
        b"\x80",
        "\u{F00E9}".as_bytes(),
        "a\u{F0100}b".as_bytes(),
        "\u{F0100}\u{F0100}\u{F0080}".as_bytes(),
        "\u{F0101}".as_bytes(),
        "\u{F0001}".as_bytes(),
        "\u{10FFFF}".as_bytes(),
        b"\xf0\x9f\x9a",
    ];

    fn text(bytes: &[u8]) -> Value {
        Value::build_text(encode(bytes).into_owned())
    }

    #[test]
    fn the_escaped_form_gives_the_bytes_and_their_order() {
        ENABLED_HERE.set(true);
        for a in TEXTS {
            let shown = encode(a);
            assert_eq!(&*decode(&shown), a);
            assert_eq!(
                matches!(shown, Cow::Borrowed(_)),
                std::str::from_utf8(a).is_ok() && !has_escapes(a)
            );
            for b in TEXTS {
                assert_eq!(compare(&shown, &encode(b)), a.cmp(b), "{a:x?} {b:x?}");
                let (long_a, long_b) = ([b"x \xe9", a].concat(), [b"x \xe9", b].concat());
                let order = compare(&encode(&long_a), &encode(&long_b));
                assert_eq!(order, long_a.cmp(&long_b), "{long_a:x?} {long_b:x?}");
            }
        }
    }

    #[test]
    fn a_record_has_the_bytes_in_a_cell() {
        ENABLED_HERE.set(true);
        for a in TEXTS {
            for b in TEXTS {
                let blob = Value::Blob(crate::types::value_blob_from_slice(a).unwrap());
                let record = |form: &dyn Fn(&[u8]) -> Vec<u8>| {
                    let mut bytes = vec![0, 1, 0, 0, 0];
                    bytes.truncate(2);
                    let (a_form, b_form) = (form(a), form(b));
                    push_varint(&mut bytes, a.len() as u64 * 2 + 12);
                    push_varint(&mut bytes, a_form.len() as u64 * 2 + 13);
                    push_varint(&mut bytes, b_form.len() as u64 * 2 + 13);
                    bytes[0] = bytes.len() as u8;
                    [&bytes[..], &[0xF3], a, &a_form, &b_form].concat()
                };
                let shown = record(&|text| encode(text).into_owned().into_bytes());
                let stored = record(&|text| text.to_vec());
                assert_eq!(
                    stored_record(&shown).unwrap_or_else(|| shown.clone()),
                    stored
                );
                assert_eq!(shown_record(&stored).unwrap_or(stored), shown);
                let values = [Value::from_i64(0xF3 - 0x100), blob, text(a), text(b)];
                let made = ImmutableRecord::from_values(&values, values.len()).unwrap();
                assert_eq!(made.get_payload(), shown);
            }
        }
        // Damaged records stay as they are.
        for damaged in [&b""[..], b"\x05\x17", b"\x02\x17\xe9", b"\xff"] {
            assert_eq!(shown_record(damaged), None);
        }
    }
}
