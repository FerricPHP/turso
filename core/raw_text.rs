//! TEXT values whose bytes are not UTF-8, and databases in UTF-16.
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
//!
//! In a database in UTF-16 the cells have that, and a register has UTF-8 all the same. All
//! databases of a connection have one encoding. The code that reads and writes cells doesn't know
//! the connection, so a statement says for its thread which encoding it is, as long as it runs
//! ([use_encoding]). `BINARY` compares the bytes that are stored, and [compare] does it the same
//! way. Half of a surrogate pair is the three bytes that it would have as a character, in the
//! escaped form.

use crate::storage::sqlite3_ondisk::{read_varint, write_varint};
use crate::types::get_serial_type_size;
use std::borrow::Cow;
use std::cell::Cell;
use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as Memory};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether the process has had a database in UTF-16.
static HAS_UTF16: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The encoding of the connection whose statement runs.
    static ENCODING: Cell<Encoding> = const { Cell::new(Encoding::Utf8) };
}

/// What the texts in the cells of a database are in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Encoding {
    #[default]
    Utf8,
    Utf16Le,
    Utf16Be,
}

/// Has the texts in cells be in another encoding, until it is dropped.
pub(crate) struct EncodingInUse(Option<Encoding>);

impl Drop for EncodingInUse {
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            ENCODING.set(before);
        }
    }
}

/// Has the thread read and write cells in `encoding`.
#[inline]
pub(crate) fn use_encoding(encoding: impl FnOnce() -> Encoding) -> EncodingInUse {
    if !HAS_UTF16.load(Memory::Relaxed) {
        return EncodingInUse(None);
    }
    EncodingInUse(Some(ENCODING.replace(encoding())))
}

/// Says that there is a database in UTF-16.
pub(crate) fn note_utf16() {
    HAS_UTF16.store(true, Memory::Relaxed);
}

/// The encoding of the cells, if it is UTF-16.
#[inline(always)]
pub(crate) fn utf16() -> Option<Encoding> {
    if !HAS_UTF16.load(Memory::Relaxed) {
        return None;
    }
    utf16_of_thread()
}

#[inline(never)]
fn utf16_of_thread() -> Option<Encoding> {
    Some(ENCODING.get()).filter(|encoding| *encoding != Encoding::Utf8)
}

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

/// The text that has these bytes in UTF-16. As in SQLite, a byte that is left over is no part of
/// it.
pub(crate) fn from_utf16(bytes: &[u8], encoding: Encoding) -> String {
    let units = bytes.chunks_exact(2).map(|unit| match encoding {
        Encoding::Utf16Be => u16::from_be_bytes([unit[0], unit[1]]),
        _ => u16::from_le_bytes([unit[0], unit[1]]),
    });
    let mut text = String::with_capacity(bytes.len() / 2);
    for c in char::decode_utf16(units) {
        match c {
            Ok(c) => {
                if (FIRST_BYTE..=LITERAL).contains(&c) {
                    text.push(LITERAL);
                }
                text.push(c);
            }
            Err(half) => {
                let half = u32::from(half.unpaired_surrogate());
                let bytes = [
                    0xE0 | half >> 12,
                    0x80 | half >> 6 & 0x3F,
                    0x80 | half & 0x3F,
                ];
                let escaped = bytes.map(|byte| char::from_u32(0xF_0000 + byte));
                text.extend(escaped.into_iter().flatten());
            }
        }
    }
    text
}

/// The bytes that the text `text` of a register has in UTF-16.
pub(crate) fn to_utf16(text: &str, encoding: Encoding) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(text.len() * 2);
    let mut add = |unit: u16| {
        bytes.extend(match encoding {
            Encoding::Utf16Be => unit.to_be_bytes(),
            _ => unit.to_le_bytes(),
        });
    };
    if !has_escapes(text.as_bytes()) {
        // (SQLite has no U+FFFE and U+FFFF.)
        let units = text.encode_utf16();
        units
            .map(|unit| if unit >= 0xFFFE { 0xFFFD } else { unit })
            .for_each(add);
        return bytes;
    }
    let raw = decode(text);
    let mut rest = &raw[..];
    while let Some((first, after)) = rest.split_first() {
        // (sqlite3Utf8Read(), but for half of a surrogate pair.)
        let more = after.iter().take_while(|byte| **byte & 0xC0 == 0x80);
        let more = if *first < 0xC0 { 0 } else { more.count() };
        let first = u32::from(*first);
        let mut c = match first {
            0xC0..=0xDF => first & 0x1F,
            0xE0..=0xEF => first & 0x0F,
            0xF0..=0xF7 => first & 0x07,
            0xF8..=0xFB => first & 0x03,
            0xFC..=0xFD => first & 0x01,
            0xFE.. => 0,
            _ => first,
        };
        for byte in &after[..more] {
            c = (c << 6).wrapping_add(u32::from(byte & 0x3F));
        }
        let is_half = c & 0xFFFF_F800 == 0xD800 && more == 2;
        if !is_half
            && (c & 0xFFFF_F800 == 0xD800 || c & 0xFFFF_FFFE == 0xFFFE || first >= 0xC0 && c < 0x80)
        {
            c = 0xFFFD;
        }
        match char::from_u32(c) {
            Some(c) => c
                .encode_utf16(&mut [0; 2])
                .iter()
                .copied()
                .for_each(&mut add),
            None => add(u16::try_from(c).unwrap_or(0xFFFD)),
        }
        rest = &after[more..];
    }
    bytes
}

/// `lhs` followed by `rhs`, if bytes at the end of the one and at the start of the other, which are
/// no character, can be one together.
#[inline]
pub(crate) fn join(lhs: &str, rhs: &str) -> Option<String> {
    if !enabled() || !has_escapes(lhs.as_bytes()) || !has_escapes(rhs.as_bytes()) {
        return None;
    }
    Some(encode(&[decode(lhs), decode(rhs)].concat()).into_owned())
}

/// What is left of `text` in a database in this encoding.
pub fn in_encoding(text: &str, encoding: Encoding) -> Cow<'_, str> {
    if encoding == Encoding::Utf8 || text.is_ascii() {
        return Cow::Borrowed(text);
    }
    Cow::Owned(from_utf16(&to_utf16(text, encoding), encoding))
}

/// The bytes of the text `text` of a register, in the encoding of the statement that runs.
#[inline]
pub fn bytes_of(text: &str) -> Cow<'_, [u8]> {
    if let Some(encoding) = utf16() {
        return Cow::Owned(to_utf16(text, encoding));
    }
    if enabled() {
        decode(text)
    } else {
        Cow::Borrowed(text.as_bytes())
    }
}

/// The text that a BLOB with these `bytes` is as TEXT, for the statement that runs.
pub fn of_blob(bytes: &[u8]) -> Cow<'_, str> {
    match utf16() {
        Some(encoding) => Cow::Owned(from_utf16(bytes, encoding)),
        None if enabled() => encode(bytes),
        None => String::from_utf8_lossy(bytes),
    }
}

/// Orders two texts by their bytes.
#[inline]
pub(crate) fn compare(lhs: &str, rhs: &str) -> Ordering {
    if let Some(encoding) = utf16() {
        return compare_in_utf16(lhs, rhs, encoding);
    }
    compare_in_utf8(lhs, rhs)
}

/// [compare] for a collation that SQLite has in UTF-8 only.
#[inline]
pub(crate) fn compare_in_utf8(lhs: &str, rhs: &str) -> Ordering {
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

#[inline(never)]
fn compare_in_utf16(lhs: &str, rhs: &str, encoding: Encoding) -> Ordering {
    let (mut a, mut b) = (lhs.chars(), rhs.chars());
    loop {
        match (a.next(), b.next()) {
            (Some(x), Some(y)) if x == y => {}
            (Some(x), Some(y)) if x.is_ascii() && y.is_ascii() => return x.cmp(&y),
            (None, None) => return Ordering::Equal,
            _ => return to_utf16(lhs, encoding).cmp(&to_utf16(rhs, encoding)),
        }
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
    if let Some(encoding) = utf16() {
        return convert_record(payload, |text| {
            Some(to_utf16(std::str::from_utf8(text).ok()?, encoding))
        });
    }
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
    if let Some(encoding) = utf16() {
        return convert_record(payload, |text| {
            Some(from_utf16(text, encoding).into_bytes())
        });
    }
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

    /// What SQLite 3.45 stores and gives back in a database in UTF-16.
    #[test]
    fn a_text_goes_to_utf16_and_back() {
        use Encoding::{Utf16Be, Utf16Le};
        for (text, big) in [
            ("", &b""[..]),
            ("a\u{e9}", b"\0a\0\xe9"),
            ("\u{1f680}", b"\xd8\x3d\xde\x80"),
            ("\u{F00FF}", b"\xdb\x80\xdc\xff"),
        ] {
            let little: Vec<u8> = big.chunks(2).flat_map(|unit| [unit[1], unit[0]]).collect();
            for (encoding, bytes) in [(Utf16Be, big), (Utf16Le, &little[..])] {
                let shown = from_utf16(bytes, encoding);
                assert_eq!(decode(&shown).as_ref(), text.as_bytes(), "{text:?}");
                assert_eq!(to_utf16(&shown, encoding), bytes, "{text:?}");
            }
        }
        // Half of a pair, and a byte that is left over.
        let half = from_utf16(b"\xd8\x3d\0a\0", Utf16Be);
        assert_eq!(decode(&half).as_ref(), b"\xed\xa0\xbda");
        assert_eq!(to_utf16(&half, Utf16Be), b"\xd8\x3d\0a");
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
    fn a_blob_in_a_text_keeps_its_bytes() {
        ENABLED_HERE.set(true);
        for a in TEXTS {
            let blob =
                |bytes: &[u8]| Value::Blob(crate::types::value_blob_from_slice(bytes).unwrap());
            assert_eq!(blob(a).exec_cast("TEXT").unwrap(), text(a), "{a:x?}");
            for b in TEXTS {
                let both = text(&[a, b].concat());
                assert_eq!(
                    text(a).exec_concat(&text(b)).unwrap(),
                    both,
                    "{a:x?} {b:x?}"
                );
                assert_eq!(
                    blob(a).exec_concat(&blob(b)).unwrap(),
                    both,
                    "{a:x?} {b:x?}"
                );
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
