use std::collections::VecDeque;
use std::io::{Read, Write};

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;

use super::grid::{Osc133MarkerSnapshot, Row};
use super::terminal_character::{
    AnsiCode, AnsiStyledUnderline, CharacterStyles, LinkAnchor, NamedColor, RcCharacterStyles,
    TerminalCharacter,
};

/// Number of most-recent scrollback rows kept uncompressed for instant scrolling/reflow.
pub const HOT_SCROLLBACK_ROWS: usize = 256;
/// Number of cold rows compressed together into one DEFLATE block.
pub const COLD_CHUNK_ROWS: usize = 256;

#[derive(Debug, Clone)]
struct CompressedChunk {
    compressed: Vec<u8>,
    row_count: usize,
    uncompressed_est_bytes: usize,
}

/// Two-tier compressed scrollback store for off-screen `Grid.lines_above` rows.
///
/// Cold rows are batched into 256-row chunks, encoded with a per-chunk style
/// palette, and compressed using `flate2::Compression::fast()`. Eviction
/// maintains exact single-row semantics by unpacking only the oldest chunk into
/// a small `oldest_evict_buf` once every 256 evictions.
#[derive(Debug, Default, Clone)]
pub struct ColdScrollback {
    oldest_evict_buf: VecDeque<Row>,
    chunks: VecDeque<CompressedChunk>,
    chunk_rows: usize,
    total_compressed_bytes: usize,
    total_uncompressed_est_bytes: usize,
}

impl ColdScrollback {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.oldest_evict_buf.is_empty() && self.chunks.is_empty()
    }

    pub fn row_count(&self) -> usize {
        self.oldest_evict_buf.len() + self.chunk_rows
    }

    pub fn compressed_bytes(&self) -> usize {
        self.total_compressed_bytes
    }

    pub fn uncompressed_est_bytes(&self) -> usize {
        self.total_uncompressed_est_bytes
    }

    pub fn clear(&mut self) {
        self.oldest_evict_buf.clear();
        self.chunks.clear();
        self.chunk_rows = 0;
        self.total_compressed_bytes = 0;
        self.total_uncompressed_est_bytes = 0;
    }

    pub fn push_chunk(&mut self, rows: Vec<Row>) {
        if rows.is_empty() {
            return;
        }
        let row_count = rows.len();
        let est_bytes: usize = rows
            .iter()
            .map(|r| {
                std::mem::size_of::<Row>()
                    + r.columns.capacity() * std::mem::size_of::<TerminalCharacter>()
            })
            .sum();
        let compressed = compress_rows(&rows);
        let comp_len = compressed.len();
        self.chunks.push_back(CompressedChunk {
            compressed,
            row_count,
            uncompressed_est_bytes: est_bytes,
        });
        self.chunk_rows += row_count;
        self.total_compressed_bytes += comp_len;
        self.total_uncompressed_est_bytes += est_bytes;
    }

    /// Access the unpacked oldest-eviction buffer for canonical continuation inspection.
    pub fn oldest_evict_buf_mut(&mut self) -> &mut VecDeque<Row> {
        &mut self.oldest_evict_buf
    }

    /// Pop the single oldest row (exact FIFO order), unpacking at most one oldest chunk on demand.
    /// Keeps `oldest_evict_buf` primed while chunks remain so callers inspecting continuation rows
    /// at the front immediately after eviction see the true next row.
    pub fn pop_front_row(&mut self) -> Option<Row> {
        if self.oldest_evict_buf.is_empty() {
            let chunk = self.chunks.pop_front()?;
            self.chunk_rows = self.chunk_rows.saturating_sub(chunk.row_count);
            self.total_compressed_bytes = self
                .total_compressed_bytes
                .saturating_sub(chunk.compressed.len());
            self.total_uncompressed_est_bytes = self
                .total_uncompressed_est_bytes
                .saturating_sub(chunk.uncompressed_est_bytes);
            self.oldest_evict_buf = decompress_rows(&chunk.compressed).into();
        }
        let popped = self.oldest_evict_buf.pop_front();
        if self.oldest_evict_buf.is_empty() {
            if let Some(next_chunk) = self.chunks.pop_front() {
                self.chunk_rows = self.chunk_rows.saturating_sub(next_chunk.row_count);
                self.total_compressed_bytes = self
                    .total_compressed_bytes
                    .saturating_sub(next_chunk.compressed.len());
                self.total_uncompressed_est_bytes = self
                    .total_uncompressed_est_bytes
                    .saturating_sub(next_chunk.uncompressed_est_bytes);
                self.oldest_evict_buf = decompress_rows(&next_chunk.compressed).into();
            }
        }
        popped
    }

    /// Pop the newest compressed chunk (for lazy backward scroll hydration without unpacking all).
    pub fn pop_back_chunk(&mut self) -> Option<Vec<Row>> {
        if let Some(chunk) = self.chunks.pop_back() {
            self.chunk_rows = self.chunk_rows.saturating_sub(chunk.row_count);
            self.total_compressed_bytes = self
                .total_compressed_bytes
                .saturating_sub(chunk.compressed.len());
            self.total_uncompressed_est_bytes = self
                .total_uncompressed_est_bytes
                .saturating_sub(chunk.uncompressed_est_bytes);
            return Some(decompress_rows(&chunk.compressed));
        }
        if !self.oldest_evict_buf.is_empty() {
            return Some(self.oldest_evict_buf.drain(..).collect());
        }
        None
    }

    /// Decompress and drain all cold rows in oldest-to-newest order.
    pub fn drain_all(&mut self) -> Vec<Row> {
        let mut out = Vec::with_capacity(self.row_count());
        out.extend(self.oldest_evict_buf.drain(..));
        while let Some(chunk) = self.chunks.pop_front() {
            out.extend(decompress_rows(&chunk.compressed));
        }
        self.chunk_rows = 0;
        self.total_compressed_bytes = 0;
        self.total_uncompressed_est_bytes = 0;
        out
    }

    /// Decompress all cold rows without mutating `self` (for `&self` dump/serialize calls).
    pub fn decompress_all_readonly(&self) -> Vec<Row> {
        if self.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.row_count());
        out.extend(self.oldest_evict_buf.iter().cloned());
        for chunk in &self.chunks {
            out.extend(decompress_rows(&chunk.compressed));
        }
        out
    }
}

// --- Compact binary codec for Row batches ---

fn encode_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn decode_u32(data: &[u8], pos: &mut usize) -> u32 {
    let mut result = 0u32;
    let mut shift = 0u32;
    while *pos < data.len() {
        let b = data[*pos];
        *pos += 1;
        result |= ((b & 0x7f) as u32) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
    }
    result
}

fn encode_opt_ansi(out: &mut Vec<u8>, code: Option<AnsiCode>) {
    match code {
        None => out.push(0),
        Some(AnsiCode::On) => out.push(1),
        Some(AnsiCode::Reset) => out.push(2),
        Some(AnsiCode::NamedColor(c)) => {
            out.push(3);
            out.push(c.palette_index());
        },
        Some(AnsiCode::RgbCode((r, g, b))) => {
            out.push(4);
            out.push(r);
            out.push(g);
            out.push(b);
        },
        Some(AnsiCode::ColorIndex(idx)) => {
            out.push(5);
            out.push(idx);
        },
        Some(AnsiCode::Underline(u)) => {
            out.push(6);
            out.push(match u {
                None => 0,
                Some(AnsiStyledUnderline::Double) => 1,
                Some(AnsiStyledUnderline::Undercurl) => 2,
                Some(AnsiStyledUnderline::Underdotted) => 3,
                Some(AnsiStyledUnderline::Underdashed) => 4,
            });
        },
    }
}

fn decode_opt_ansi(data: &[u8], pos: &mut usize) -> Option<AnsiCode> {
    let tag = data[*pos];
    *pos += 1;
    match tag {
        0 => None,
        1 => Some(AnsiCode::On),
        2 => Some(AnsiCode::Reset),
        3 => {
            let idx = data[*pos];
            *pos += 1;
            let nc = match idx {
                0 => NamedColor::Black,
                1 => NamedColor::Red,
                2 => NamedColor::Green,
                3 => NamedColor::Yellow,
                4 => NamedColor::Blue,
                5 => NamedColor::Magenta,
                6 => NamedColor::Cyan,
                7 => NamedColor::White,
                8 => NamedColor::BrightBlack,
                9 => NamedColor::BrightRed,
                10 => NamedColor::BrightGreen,
                11 => NamedColor::BrightYellow,
                12 => NamedColor::BrightBlue,
                13 => NamedColor::BrightMagenta,
                14 => NamedColor::BrightCyan,
                _ => NamedColor::BrightWhite,
            };
            Some(AnsiCode::NamedColor(nc))
        },
        4 => {
            let r = data[*pos];
            let g = data[*pos + 1];
            let b = data[*pos + 2];
            *pos += 3;
            Some(AnsiCode::RgbCode((r, g, b)))
        },
        5 => {
            let idx = data[*pos];
            *pos += 1;
            Some(AnsiCode::ColorIndex(idx))
        },
        6 => {
            let u = data[*pos];
            *pos += 1;
            let styled = match u {
                1 => Some(AnsiStyledUnderline::Double),
                2 => Some(AnsiStyledUnderline::Undercurl),
                3 => Some(AnsiStyledUnderline::Underdotted),
                4 => Some(AnsiStyledUnderline::Underdashed),
                _ => None,
            };
            Some(AnsiCode::Underline(styled))
        },
        _ => None,
    }
}

fn encode_styles(out: &mut Vec<u8>, s: &CharacterStyles) {
    encode_opt_ansi(out, s.foreground);
    encode_opt_ansi(out, s.background);
    encode_opt_ansi(out, s.underline_color);
    encode_opt_ansi(out, s.strike);
    encode_opt_ansi(out, s.hidden);
    encode_opt_ansi(out, s.reverse);
    encode_opt_ansi(out, s.slow_blink);
    encode_opt_ansi(out, s.fast_blink);
    encode_opt_ansi(out, s.underline);
    encode_opt_ansi(out, s.bold);
    encode_opt_ansi(out, s.dim);
    encode_opt_ansi(out, s.italic);
    match s.link_anchor {
        None => out.push(0),
        Some(LinkAnchor::Start(id)) => {
            out.push(1);
            out.extend_from_slice(&id.to_le_bytes());
        },
        Some(LinkAnchor::End) => out.push(2),
    }
    out.push(u8::from(s.styled_underlines_enabled));
}

fn decode_styles(data: &[u8], pos: &mut usize) -> CharacterStyles {
    let foreground = decode_opt_ansi(data, pos);
    let background = decode_opt_ansi(data, pos);
    let underline_color = decode_opt_ansi(data, pos);
    let strike = decode_opt_ansi(data, pos);
    let hidden = decode_opt_ansi(data, pos);
    let reverse = decode_opt_ansi(data, pos);
    let slow_blink = decode_opt_ansi(data, pos);
    let fast_blink = decode_opt_ansi(data, pos);
    let underline = decode_opt_ansi(data, pos);
    let bold = decode_opt_ansi(data, pos);
    let dim = decode_opt_ansi(data, pos);
    let italic = decode_opt_ansi(data, pos);
    let link_tag = data[*pos];
    *pos += 1;
    let link_anchor = match link_tag {
        1 => {
            let id = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
            *pos += 2;
            Some(LinkAnchor::Start(id))
        },
        2 => Some(LinkAnchor::End),
        _ => None,
    };
    let styled_underlines_enabled = data[*pos] != 0;
    *pos += 1;
    CharacterStyles {
        foreground,
        background,
        underline_color,
        strike,
        hidden,
        reverse,
        slow_blink,
        fast_blink,
        underline,
        bold,
        dim,
        italic,
        link_anchor,
        styled_underlines_enabled,
    }
}

fn styles_equal(a: &CharacterStyles, b: &CharacterStyles) -> bool {
    a == b && a.styled_underlines_enabled == b.styled_underlines_enabled
}

fn intern_style(palette: &mut Vec<CharacterStyles>, style: &CharacterStyles) -> u32 {
    if let Some(idx) = palette
        .iter()
        .position(|existing| styles_equal(existing, style))
    {
        return idx as u32;
    }
    let idx = palette.len() as u32;
    palette.push(*style);
    idx
}

fn compress_rows(rows: &[Row]) -> Vec<u8> {
    let mut palette: Vec<CharacterStyles> = Vec::new();
    let mut row_body: Vec<u8> = Vec::with_capacity(rows.len() * 64);

    encode_u32(&mut row_body, rows.len() as u32);
    for row in rows {
        let meta = row.cold_snapshot_meta();
        let flags = u8::from(meta.is_canonical)
            | (u8::from(meta.may_have_groups) << 1)
            | (u8::from(meta.only_single_width) << 2)
            | (u8::from(meta.link_scan_pending) << 3);
        row_body.push(flags);
        encode_u32(&mut row_body, meta.trailing_blanks);
        encode_opt_ansi(&mut row_body, meta.bg_color);
        encode_u32(&mut row_body, meta.osc133_markers.len() as u32);
        for m in &meta.osc133_markers {
            encode_u32(&mut row_body, m.column as u32);
            row_body.push(m.kind_tag);
            if m.kind_tag == 3 {
                match m.exit_code {
                    Some(code) => {
                        row_body.push(1);
                        row_body.extend_from_slice(&code.to_le_bytes());
                    },
                    None => row_body.push(0),
                }
            }
        }
        encode_u32(&mut row_body, row.columns.len() as u32);
        let mut last_style_idx = u32::MAX;
        for tc in &row.columns {
            let style_idx = intern_style(&mut palette, &tc.styles);
            let width = tc.width() as u8;
            let text = tc.text();
            let bytes = text.as_bytes();
            let same_style = style_idx == last_style_idx;
            let is_single_ascii = bytes.len() == 1 && bytes[0] < 0x80 && width == 1;
            if same_style && is_single_ascii {
                // Fast path: 1 byte per plain ASCII cell sharing style!
                row_body.push(bytes[0]);
            } else {
                // Tagged cell: 0x80 | (same_style ? 0 : 1) | (width == 1 ? 0 : 2)
                let mut tag = 0x80u8;
                if !same_style {
                    tag |= 0x01;
                }
                if width != 1 {
                    tag |= 0x02;
                }
                row_body.push(tag);
                if !same_style {
                    encode_u32(&mut row_body, style_idx);
                    last_style_idx = style_idx;
                }
                if width != 1 {
                    row_body.push(width);
                }
                encode_u32(&mut row_body, bytes.len() as u32);
                row_body.extend_from_slice(bytes);
            }
        }
    }

    let mut raw = Vec::with_capacity(palette.len() * 24 + row_body.len() + 8);
    encode_u32(&mut raw, palette.len() as u32);
    for style in &palette {
        encode_styles(&mut raw, style);
    }
    raw.extend_from_slice(&row_body);

    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw).expect("deflate write to Vec");
    encoder.finish().expect("deflate finish")
}

fn decompress_rows(compressed: &[u8]) -> Vec<Row> {
    let mut decoder = DeflateDecoder::new(compressed);
    let mut data = Vec::new();
    decoder.read_to_end(&mut data).expect("deflate decode");

    let mut pos = 0usize;
    let palette_len = decode_u32(&data, &mut pos) as usize;
    let mut palette: Vec<RcCharacterStyles> = Vec::with_capacity(palette_len);
    for _ in 0..palette_len {
        palette.push(RcCharacterStyles::from(decode_styles(&data, &mut pos)));
    }

    let row_count = decode_u32(&data, &mut pos) as usize;
    let mut rows = Vec::with_capacity(row_count);
    for _ in 0..row_count {
        let flags = data[pos];
        pos += 1;
        let is_canonical = (flags & 0x01) != 0;
        let may_have_groups = (flags & 0x02) != 0;
        let only_single_width = (flags & 0x04) != 0;
        let link_scan_pending = (flags & 0x08) != 0;
        let trailing_blanks = decode_u32(&data, &mut pos);
        let bg_color = decode_opt_ansi(&data, &mut pos);
        let marker_count = decode_u32(&data, &mut pos) as usize;
        let mut osc133_markers = Vec::with_capacity(marker_count);
        for _ in 0..marker_count {
            let column = decode_u32(&data, &mut pos) as usize;
            let kind_tag = data[pos];
            pos += 1;
            let exit_code = if kind_tag == 3 {
                let has_code = data[pos] != 0;
                pos += 1;
                if has_code {
                    let code = i32::from_le_bytes([
                        data[pos],
                        data[pos + 1],
                        data[pos + 2],
                        data[pos + 3],
                    ]);
                    pos += 4;
                    Some(code)
                } else {
                    None
                }
            } else {
                None
            };
            osc133_markers.push(Osc133MarkerSnapshot {
                column,
                kind_tag,
                exit_code,
            });
        }
        let col_count = decode_u32(&data, &mut pos) as usize;
        let mut columns = Vec::with_capacity(col_count);
        let mut current_style = RcCharacterStyles::Reset;
        for _ in 0..col_count {
            let b = data[pos];
            pos += 1;
            if b < 0x80 {
                columns.push(TerminalCharacter::new_with_width(
                    b as char,
                    1,
                    current_style.clone(),
                ));
            } else {
                if (b & 0x01) != 0 {
                    let style_idx = decode_u32(&data, &mut pos) as usize;
                    current_style = palette[style_idx].clone();
                }
                let width = if (b & 0x02) != 0 {
                    let w = data[pos];
                    pos += 1;
                    w
                } else {
                    1
                };
                let byte_len = decode_u32(&data, &mut pos) as usize;
                let s = std::str::from_utf8(&data[pos..pos + byte_len]).unwrap_or(" ");
                pos += byte_len;
                let mut chars = s.chars();
                let first = chars.next().unwrap_or(' ');
                if chars.next().is_none() {
                    columns.push(TerminalCharacter::new_with_width(
                        first,
                        width,
                        current_style.clone(),
                    ));
                } else if let Some(tc) =
                    TerminalCharacter::from_cluster(s, width as usize, current_style.clone())
                {
                    columns.push(tc);
                } else {
                    columns.push(TerminalCharacter::new_with_width(
                        first,
                        width,
                        current_style.clone(),
                    ));
                }
            }
        }
        rows.push(Row::from_cold_snapshot(
            columns,
            trailing_blanks,
            bg_color,
            is_canonical,
            may_have_groups,
            only_single_width,
            link_scan_pending,
            osc133_markers,
        ));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panes::terminal_character::DEFAULT_STYLES;
    use std::time::Instant;

    fn row_text(row: &Row) -> String {
        let mut s = String::new();
        for tc in &row.columns {
            tc.push_text_to(&mut s);
        }
        s
    }

    fn sample_colored_row(i: usize) -> Row {
        let style_green = RcCharacterStyles::from(CharacterStyles {
            foreground: Some(AnsiCode::NamedColor(NamedColor::Green)),
            ..DEFAULT_STYLES
        });
        let style_plain = RcCharacterStyles::Reset;
        let line = format!(
            "2026-12-17T04:22:{:02}Z [INFO] agent_worker pane=12 step={i:05} status=ok payload=src/panes/grid.rs:617 elapsed=12.4ms",
            i % 60
        );
        let mut cols = Vec::with_capacity(line.len());
        for (idx, ch) in line.chars().enumerate() {
            let st = if idx < 28 {
                style_green.clone()
            } else {
                style_plain.clone()
            };
            cols.push(TerminalCharacter::new_with_width(ch, 1, st));
        }
        let mut row = Row::from_columns(cols);
        row.is_canonical = true;
        row
    }

    #[test]
    fn lossless_roundtrip_and_fifo_eviction() {
        let mut cold = ColdScrollback::new();
        let original: Vec<Row> = (0..512).map(sample_colored_row).collect();
        cold.push_chunk(original[..256].to_vec());
        cold.push_chunk(original[256..].to_vec());
        assert_eq!(cold.row_count(), 512);

        // Evict 10 oldest rows one by one and verify exact order.
        for i in 0..10 {
            let popped = cold.pop_front_row().expect("popped row");
            assert_eq!(row_text(&popped), row_text(&original[i]));
            assert_eq!(
                popped.columns[0].styles.foreground,
                Some(AnsiCode::NamedColor(NamedColor::Green))
            );
        }
        assert_eq!(cold.row_count(), 502);

        // Drain the rest and verify exact round-trip.
        let rest = cold.drain_all();
        assert_eq!(rest.len(), 502);
        assert_eq!(row_text(&rest[0]), row_text(&original[10]));
        assert_eq!(row_text(&rest[501]), row_text(&original[511]));
        assert!(cold.is_empty());
    }

    #[test]
    fn benchmark_10k_colored_rows_achieves_over_10x_compression() {
        let mut cold = ColdScrollback::new();
        let start_compress = Instant::now();
        for chunk_idx in 0..(10_000 / COLD_CHUNK_ROWS) {
            let base = chunk_idx * COLD_CHUNK_ROWS;
            let rows: Vec<Row> = (base..base + COLD_CHUNK_ROWS)
                .map(sample_colored_row)
                .collect();
            cold.push_chunk(rows);
        }
        let compress_ms = start_compress.elapsed().as_secs_f64() * 1000.0;

        let est = cold.uncompressed_est_bytes();
        let comp = cold.compressed_bytes();
        let ratio = est as f64 / comp.max(1) as f64;

        let start_decompress = Instant::now();
        let hydrated = cold.decompress_all_readonly();
        let decompress_ms = start_decompress.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(hydrated.len(), cold.row_count());
        assert!(
            ratio >= 10.0,
            "expected >=10x compression on 10k colored rows, got {ratio:.1}x ({est} -> {comp} bytes)"
        );
        eprintln!(
            "COLD_SCROLLBACK_BENCH_LOGS: rows={} uncompressed={:.2} MiB compressed={:.2} KiB ratio={:.1}x compress={:.1}ms decompress={:.1}ms",
            hydrated.len(),
            est as f64 / (1024.0 * 1024.0),
            comp as f64 / 1024.0,
            ratio,
            compress_ms,
            decompress_ms,
        );
    }

    #[test]
    fn benchmark_realistic_mixed_code_and_json_achieves_over_20x_compression() {
        let mut cold = ColdScrollback::new();
        let templates = [
            "error[E0382]: borrow of moved value: `session_state` --> zellij-server/src/panes/grid.rs:",
            "{\"event\":\"delta\",\"seq\":",
            "   Compiling zellij-server v0.47.0 (/Users/airydawg/dev/zellij-opt/zellij-server) [target/release]",
            "drwxr-xr-x 14 minidawg minidawg 4096 Dec 17 09:54 /home/minidawg/dev/theConductor/src/runtime/",
            "pub fn transfer_rows_to_lines_above(&mut self, count: usize) -> Result<usize, Error> { // line ",
            "WARNING: tailscale0 rx_bytes=24592364 tx_bytes=3768664 rtt_ms=153.7 relay=sin cwnd=10 id=",
        ];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let styles = [
            RcCharacterStyles::Reset,
            RcCharacterStyles::from(CharacterStyles {
                foreground: Some(AnsiCode::NamedColor(NamedColor::Red)),
                bold: Some(AnsiCode::On),
                ..DEFAULT_STYLES
            }),
            RcCharacterStyles::from(CharacterStyles {
                foreground: Some(AnsiCode::NamedColor(NamedColor::Cyan)),
                ..DEFAULT_STYLES
            }),
            RcCharacterStyles::from(CharacterStyles {
                foreground: Some(AnsiCode::RgbCode((180, 220, 120))),
                ..DEFAULT_STYLES
            }),
        ];

        let t0 = Instant::now();
        for chunk_idx in 0..(10_000 / COLD_CHUNK_ROWS) {
            let mut rows = Vec::with_capacity(COLD_CHUNK_ROWS);
            for j in 0..COLD_CHUNK_ROWS {
                let n = chunk_idx * COLD_CHUNK_ROWS + j;
                let r = next_u64();
                let line = format!("{}{}:{:016x}", templates[n % templates.len()], n, r);
                let st = &styles[n % styles.len()];
                let cols = line
                    .chars()
                    .map(|c| TerminalCharacter::new_with_width(c, 1, st.clone()))
                    .collect();
                let mut row = Row::from_columns(cols);
                row.is_canonical = true;
                rows.push(row);
            }
            cold.push_chunk(rows);
        }
        let compress_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est = cold.uncompressed_est_bytes();
        let comp = cold.compressed_bytes();
        let ratio = est as f64 / comp.max(1) as f64;
        let t1 = Instant::now();
        let hydrated = cold.decompress_all_readonly();
        let decompress_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(hydrated.len(), cold.row_count());
        assert!(
            ratio >= 20.0,
            "expected >=20x compression on mixed code+hashes, got {ratio:.1}x ({est} -> {comp})"
        );
        eprintln!(
            "COLD_SCROLLBACK_BENCH_MIXED: rows={} uncompressed={:.2} MiB compressed={:.2} KiB ratio={:.1}x compress={:.1}ms decompress={:.1}ms",
            hydrated.len(),
            est as f64 / (1024.0 * 1024.0),
            comp as f64 / 1024.0,
            ratio,
            compress_ms,
            decompress_ms,
        );
    }

    #[test]
    fn grid_spills_to_cold_scrollback_and_hydrates_on_dump_and_scroll() {
        use crate::panes::grid::Grid;
        use crate::panes::kitty_graphics::KittyImageStore;
        use crate::panes::link_handler::LinkHandler;
        use crate::panes::sixel::SixelImageStore;
        use std::cell::RefCell;
        use std::rc::Rc;
        use zellij_utils::data::Palette;

        let mut grid = Grid::new(
            24,
            80,
            Rc::new(RefCell::new(Palette::default())),
            Rc::new(RefCell::new(std::collections::HashMap::new())),
            Rc::new(RefCell::new(LinkHandler::new())),
            Rc::new(RefCell::new(None)),
            Rc::new(RefCell::new(SixelImageStore::default())),
            Rc::new(RefCell::new(KittyImageStore::default())),
            Default::default(),
            false,
            false,
            false,
            true,
            false,
        );

        let mut parser = crate::vt_parser::Parser::new();
        let total_lines = 1200usize;
        for i in 0..total_lines {
            let line = format!("\x1b[32mgrid-line-{i:04}-payload-alpha\x1b[0m\r\n");
            parser.feed(&mut grid, line.as_bytes());
        }

        let (cold_rows, comp_bytes, uncomp_bytes) = grid.cold_scrollback_stats();
        assert!(
            cold_rows >= 512,
            "expected >=512 cold rows, got {cold_rows}"
        );
        assert!(
            comp_bytes * 10 < uncomp_bytes,
            "expected >10x ratio in live Grid, got {uncomp_bytes} -> {comp_bytes}"
        );

        // Read-only dump_screen(true) must include the earliest compressed rows!
        let full_dump = grid.dump_screen(true);
        assert!(full_dump.contains("grid-line-0000-payload-alpha"));
        assert!(full_dump.contains("grid-line-1199-payload-alpha"));

        // Scrolling up past hot rows hydrates seamlessly!
        grid.move_viewport_up(300);
        let (cold_after_scroll, _, _) = grid.cold_scrollback_stats();
        assert_eq!(cold_after_scroll, 0);
        assert!(grid.lines_above.len() + grid.lines_below.len() > 1100);
    }
}
