//! Event codec by Yihao WANG.
//! Assign IDs in chronological event-ID order. Encode one occurrence chain per
//! repository using ranks among the rows that have not yet been assigned.
//! Repository names are split and deduplicated before byte prediction.
//! All predictor state is learned from columns already decoded. No saved dictionary.
use crate::{codec::EventCodec, EventKey, EventValue, Repo};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use std::{
    collections::HashMap,
    error::Error,
    io::{Error as IoErr, ErrorKind},
};
type Row = (EventKey, EventValue);
type Res<T> = Result<T, Box<dyn Error>>;
pub struct WangCodec;
fn bad() -> Box<dyn Error> {
    Box::new(IoErr::new(ErrorKind::InvalidData, "invalid event stream"))
}

// A binary range coder with a shared encoder and decoder path.
struct Coder<'a> {
    input: &'a [u8],
    at: usize,
    lo: u64,
    hi: u64,
    code: u64,
    out: Vec<u8>,
    enc: bool,
    model: Vec<[u16; 2]>,
}
impl<'a> Coder<'a> {
    fn new(src: Option<&'a [u8]>) -> Self {
        let input = src.unwrap_or(&[]);
        let code = if input.len() >= 8 {
            u64::from_be_bytes(input[..8].try_into().unwrap())
        } else {
            0
        };
        Self {
            input,
            at: 8,
            lo: 0,
            hi: u64::MAX,
            code,
            out: vec![],
            enc: src.is_none(),
            model: vec![[0, 0]; 1 << 20],
        }
    }
    #[inline(always)]
    fn bit(&mut self, b: usize, p: u32) -> usize {
        let mid = self.lo + ((self.hi - self.lo) >> 16) * (65536 - p.clamp(1, 65535)) as u64;
        let v = if self.enc {
            b
        } else {
            (self.code > mid) as usize
        };
        if v == 0 {
            self.hi = mid
        } else {
            self.lo = mid + 1
        }
        while (self.lo ^ self.hi) >> 56 == 0 {
            if self.enc {
                self.out.push((self.lo >> 56) as u8)
            } else {
                self.code =
                    (self.code << 8) | self.input.get(self.at).copied().unwrap_or_default() as u64;
                self.at += 1;
            }
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 255;
        }
        v
    }
    fn finish(mut self) -> Bytes {
        self.out.extend_from_slice(&self.lo.to_be_bytes());
        Bytes::from(self.out)
    }

    #[inline]
    fn adapt(&mut self, x: usize, h: usize) -> usize {
        let i = (h.wrapping_mul(0x9e3779b97f4a7c15) >> 44) & 0xfffff;
        let [a, b] = self.model[i];
        let p = (((b as u64) * 4 + 1) * 65536 / ((a as u64 + b as u64) * 4 + 2)) as u32;
        let v = self.bit(x, p);
        let y = &mut self.model[i];
        y[v] += 1;
        if y[v] >= 32000 {
            y[0] = (y[0] + 1) / 2;
            y[1] = (y[1] + 1) / 2;
        }
        v
    }
    fn fixed(&mut self, v: u64, n: usize) -> u64 {
        let mut y = 0;
        for i in (0..n).rev() {
            y = (y << 1) | self.bit((v >> i) as usize & 1, 32768) as u64;
        }
        y
    }
    fn num(&mut self, ctx: usize, v: u64) -> u64 {
        // Code the bit length in unary, then predict up to five significant bits.
        let x = v.wrapping_add(1);
        let n = x.checked_ilog2().unwrap_or(63) as usize;
        let mut a = 0;
        while a < 63 && self.adapt((n > a) as usize, (ctx << 13) + a) == 1 {
            a += 1;
        }
        let mut y = 1u64;
        let lim = a.min(5);
        for k in 0..lim {
            let b = (x >> (a - 1 - k)) as usize & 1;
            y = y * 2 + self.adapt(b, (ctx << 13) + (a << 6) + y as usize) as u64;
        }
        if a > lim {
            y = (y << (a - lim)) | self.fixed(x, a - lim);
        }
        y - 1
    }
    fn string(&mut self, k: usize, s: &str) -> Res<String> {
        let n = self.num(k, s.len() as u64) as usize;
        if n > 1 << 22 {
            return Err(bad());
        }
        let mut b = Vec::with_capacity(n);
        for i in 0..n {
            b.push(self.fixed(s.as_bytes().get(i).copied().unwrap_or(0) as u64, 8) as u8);
        }
        Ok(String::from_utf8(b)?)
    }
}
fn zig(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}
fn unzig(y: u64) -> i64 {
    ((y >> 1) as i64) ^ -((y & 1) as i64)
}
fn hour(sec: i64) -> String {
    DateTime::<Utc>::from_timestamp(sec, 0)
        .map(|t| t.format("%Y-%m-%dT%H:%M:%SZ").to_string())
        .unwrap_or_default()
}

// Track the unassigned event slots and the recency rank of each string.
struct Fenwick(Vec<i32>);
impl Fenwick {
    fn new(n: usize) -> Self {
        Self(vec![0; n + 1])
    }
    fn add(&mut self, i: usize, v: i32) {
        let mut j = i + 1;
        while j < self.0.len() {
            self.0[j] += v;
            j += j & j.wrapping_neg();
        }
    }
    fn sum(&self, i: usize) -> usize {
        let mut t = 0;
        let mut j = i;
        while j > 0 {
            t += self.0[j];
            j &= j - 1;
        }
        t as usize
    }
    fn select(&self, mut rank: usize) -> usize {
        let mut step = self.0.len().next_power_of_two() >> 1;
        let mut pos = 0;
        while step > 0 {
            let q = pos + step;
            if q < self.0.len() && self.0[q] as usize <= rank {
                rank -= self.0[q] as usize;
                pos = q;
            }
            step >>= 1;
        }
        pos
    }
}
#[derive(Default)]
struct Data {
    ids: Vec<u64>,
    times: Vec<i64>,
    types: Vec<usize>,
    symbols: Vec<String>,
    refs: Vec<usize>,
    rids: Vec<u64>,
    names: Vec<String>,
    fresh: Vec<usize>,
}
impl Data {
    fn load(events: &[Row]) -> Option<Self> {
        if events.len() > 20_000_000 {
            return None;
        }
        let mut z = Data::default();
        let mut objects = HashMap::new();
        let mut symbols = HashMap::new();
        let mut rows = Vec::with_capacity(events.len());
        for (k, v) in events {
            let i = k.id.parse::<u64>().ok()?;
            if v.repo.name.len() > 5000
                || k.event_type.len() > 1 << 22
                || !v.repo.name.contains('/')
                || v.repo.name.bytes().any(|x| x < 9)
                || i >= i64::MAX as u64
                || v.repo.id >= i64::MAX as u64
                || i.to_string() != k.id
                || v.repo.url.strip_prefix("https://api.github.com/repos/")
                    != Some(v.repo.name.as_str())
            {
                return None;
            }
            rows.push((i, k, v));
        }
        rows.sort_by_key(|x| x.0);
        let mut when = HashMap::new();
        for (id, k, v) in rows {
            z.ids.push(id);
            let t = if let Some(&t) = when.get(&v.created_at) {
                t
            } else {
                let t = DateTime::parse_from_rfc3339(&v.created_at)
                    .ok()?
                    .timestamp();
                if hour(t) != v.created_at {
                    return None;
                }
                when.insert(&v.created_at, t);
                t
            };
            z.times.push(t);
            z.types
                .push(*symbols.entry(&k.event_type).or_insert_with(|| {
                    z.symbols.push(k.event_type.clone());
                    z.symbols.len() - 1
                }));
            let ix = *objects.entry((v.repo.id, &v.repo.name)).or_insert_with(|| {
                z.rids.push(v.repo.id);
                z.names.push(v.repo.name.clone());
                z.names.len() - 1
            });
            z.refs.push(ix);
        }
        Some(z)
    }
    fn expand(self) -> Res<Vec<Row>> {
        let mut out: Vec<Row> = Vec::with_capacity(self.ids.len());
        let mut times = HashMap::new();
        for (i, id) in self.ids.into_iter().enumerate() {
            let r = self.refs[i];
            let name = self.names[r].clone();
            let url = format!("https://api.github.com/repos/{name}");
            let created_at = times
                .entry(self.times[i])
                .or_insert_with(|| hour(self.times[i]))
                .clone();
            out.push((
                EventKey {
                    id: id.to_string(),
                    event_type: self.symbols[self.types[i]].clone(),
                },
                EventValue {
                    repo: Repo {
                        id: self.rids[r],
                        name,
                        url,
                    },
                    created_at,
                },
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }
    fn columns(&mut self, c: &mut Coder) -> Res<()> {
        let n = c.num(1, self.ids.len() as u64) as usize;
        if n > 20_000_000 {
            return Err(bad());
        }
        self.ids.resize(n, 0);
        self.times.resize(n, 0);
        self.types.resize(n, 0);
        self.refs.resize(n, 0);
        let count = c.num(2, self.symbols.len() as u64) as usize;
        if count > n {
            return Err(bad());
        }
        self.symbols.resize(count, String::new());
        for s in &mut self.symbols {
            *s = c.string(3, s)?;
        }
        let mut last = 0;
        for i in 0..n {
            let d = if c.enc { self.ids[i] - last } else { 1 };
            last += c.num(4, d);
            self.ids[i] = last;
        }

        let mut t = 0;
        for i in 0..n {
            t += unzig(c.num(5, if c.enc { zig(self.times[i] - t) } else { 0 }));
            self.times[i] = t;
        }

        // The first free row starts a chain. Following links before starting the
        // next chain avoids sending repository identifiers for repeated events.
        let mut links = vec![n; n];
        if c.enc {
            let mut last = vec![n; self.rids.len()];
            for i in (0..n).rev() {
                let x = self.refs[i];
                links[i] = last[x];
                last[x] = i;
            }
        } else {
            self.refs.fill(n);
        }
        let mut free = Fenwick::new(n);
        for i in 0..n {
            free.add(i, 1);
        }
        let mut m = 0;
        for i in 0..n {
            let assigned = if c.enc {
                self.refs[i] < m
            } else {
                self.refs[i] < n
            };
            if assigned {
                continue;
            }
            self.fresh.push(i);
            let mut j = i;
            let mut g = 0;
            let mut freq: usize = 0;
            loop {
                self.refs[j] = m;
                let pos = free.sum(j);
                free.add(j, -1);
                let f = (freq + 1).ilog2().min(7) as usize;
                let ctx = g + f * 16;
                let y = c.adapt((links[j] != n) as usize, 0x4200_0000 + ctx);
                if y == 0 {
                    break;
                }
                let rank = if c.enc { free.sum(links[j]) - pos } else { 0 };
                let rank = c.num(2300 + ctx, rank as u64) as usize;
                if rank >= n {
                    return Err(bad());
                }
                let q = free.select(pos + rank);
                if q >= n {
                    return Err(bad());
                }
                g = 1
                    + ((self.times[q] - self.times[j]).unsigned_abs() + 1)
                        .ilog2()
                        .min(14) as usize;
                j = q;
                freq += 1;
            }
            m += 1;
        }

        self.rids.resize(m, 0);
        self.names.resize(m, String::new());
        // Both adjacent time gaps are already known at the type-coding stage.
        let mut future = vec![n; m];
        let mut gaps = vec![0; n];
        for i in (0..n).rev() {
            let x = self.refs[i];
            let j = future[x];
            gaps[i] = if j == n {
                0
            } else {
                1 + ((self.times[j] - self.times[i]).unsigned_abs() + 1).ilog2() as usize
            };
            future[x] = i;
        }
        let mut last = vec![n; m];
        for i in 0..n {
            let x = self.refs[i];
            let j = last[x];
            last[x] = i;
            let fut = match gaps[i] {
                0 => 0,
                1..=3 => 1,
                4..=7 => 2,
                _ => 3,
            };
            let ctx = if j == n {
                fut
            } else {
                let d = (self.times[i] - self.times[j]).unsigned_abs();
                let prev = match d {
                    0 => 0,
                    1..=2 => 1,
                    3..=7 => 2,
                    8..=40 => 3,
                    41..=300 => 4,
                    301..=2000 => 5,
                    _ => 6,
                };
                8 + (self.types[j].min(40) * 7 + prev) * 4 + fut
            };
            self.types[i] = c.num(1024 + ctx, self.types[i] as u64) as usize;
            if self.types[i] >= count {
                return Err(bad());
            }
        }

        let mut peak = 0u64;
        for j in 0..m {
            let r = self.rids[j];
            let ty = self.types[self.fresh[j]].min(250);
            let flag = c.adapt((r > peak) as usize, 0x3800_0000 + ty);
            let v = if c.enc { r.abs_diff(peak) } else { 0 };
            let y = c.num(8 + ty * 2 + flag, v);
            let rid = if flag != 0 {
                peak.checked_add(y)
            } else {
                peak.checked_sub(y)
            }
            .ok_or_else(bad)?;
            self.rids[j] = rid;
            peak = peak.max(rid);
        }

        self.store_names(c)?;
        Ok(())
    }
}
impl WangCodec {
    pub fn new() -> Self {
        Self
    }
}
impl EventCodec for WangCodec {
    fn name(&self) -> &str {
        "Yihao WANG (WangYihao-Nik)"
    }
    fn encode(&self, events: &[Row]) -> Res<Bytes> {
        let Some(mut z) = Data::load(events) else {
            let mut bytes = vec![0];
            let mut rows: Vec<_> = events.iter().collect();
            rows.sort_by(|a, b| a.0.cmp(&b.0));
            zstd::stream::copy_encode(&serde_json::to_vec(&rows)?[..], &mut bytes, 12)?;
            return Ok(Bytes::from(bytes));
        };
        let mut c = Coder::new(None);
        c.out.push(1);
        z.columns(&mut c)?;
        Ok(c.finish())
    }
    fn decode(&self, bytes: &[u8]) -> Res<Vec<Row>> {
        if bytes.first() == Some(&0) {
            return Ok(serde_json::from_reader(zstd::stream::read::Decoder::new(
                &bytes[1..],
            )?)?);
        }
        if bytes.len() < 9 || bytes[0] != 1 {
            return Err(bad());
        }
        let mut z = Data::default();
        let mut c = Coder::new(Some(&bytes[1..]));
        z.columns(&mut c)?;
        if c.at > bytes.len() - 1 {
            return Err(bad());
        }
        z.expand()
    }
}

const F: usize = 16;
const W: usize = 20;
fn spread(x: u64) -> u64 {
    let mut y = x.wrapping_mul(0x9e3779b97f4a7c15);
    y ^= y >> 29;
    y.wrapping_mul(0x94d049bb133111eb)
}
fn cat(v: u8) -> u64 {
    match v {
        0 => 0,
        b'a'..=b'z' => 1,
        b'A'..=b'Z' => 2,
        b'0'..=b'9' => 3,
        b'-' => 4,
        b'_' => 5,
        b'.' => 6,
        _ => 7,
    }
}
// A context mixer for the two text streams. Each hash entry contains a
// tag and two counts. All weight updates and bit decisions use integers.
struct CharModel {
    table: Vec<u32>,
    hist: [u8; 32],
    weights: Vec<[i32; W]>,
    sig: [u16; 6145],
    log: [i32; 256],
    cl: u64,
}
impl CharModel {
    fn new() -> Self {
        let mut m = Self {
            table: vec![0; 1 << 24],
            hist: [0; 32],
            weights: vec![[0; W]; 4096],
            sig: [0; 6145],
            log: [0; 256],
            cl: 0,
        };
        for i in 0..=6144 {
            m.sig[i] = (65536. / (1. + ((3072. - i as f64) / 256.).exp()))
                .round()
                .clamp(1., 65535.) as u16;
        }
        for i in 0..256 {
            m.log[i] = ((i as f64 + 0.22).ln() * 256.).round() as i32;
        }
        for b in 0..8 {
            let v = &mut m.weights[b];
            v[0] = 6000;
            v[1] = 12000;
            v[2] = 12000;
            v[3] = 9000;
            v[4] = 6000;
            v[5] = 4500;
            v[6] = 3000;
            v[7] = 2000;
            v[8] = 1000;
            v[9] = 1000;
        }
        m
    }
    #[inline]
    fn byte(&mut self, c: &mut Coder, value: u8, field: usize, pos: usize, style: usize) -> u8 {
        let mut h = [0u64; F];
        let mut v = 0u64;
        let mut low = 0u64;
        let a = self.hist[0] as u64;
        let b = self.hist[1] as u64;
        let cc = self.hist[2] as u64;
        for i in 0..16 {
            v = v.wrapping_mul(263).wrapping_add(self.hist[i] as u64 + 1);
            match i {
                0..=4 => h[i + 1] = v,
                5 => h[6] = v,
                7 => h[7] = v,
                10 => h[8] = v,
                15 => h[9] = v,
                _ => {}
            }
            low = low
                .wrapping_mul(263)
                .wrapping_add(self.hist[i].to_ascii_lowercase() as u64 + 1);
            if i == 2 {
                h[10] = low
            }
            if i == 5 {
                h[11] = low
            }
        }
        h[12] = self.cl & 0x3ffff;
        h[13] = (self.cl & 0x7fff) * 256 + a;
        h[14] = (((pos.min(9) * 2 + field) * 256) as u64 + a) * 256 + b;
        h[15] = a + 256 * cc + 65536 * (self.cl & 63);
        for j in 0..F {
            h[j] = spread(h[j] ^ ((j as u64 + 1) << 51));
        }
        let mut pre = 1usize;
        for bit in (0..8).rev() {
            let mut x = [0i32; W];
            let mut indices = [0usize; F];
            let mut exist = 0;
            let mut nz = 0;
            let seed = (pre as u64).wrapping_mul(0x78542fc323ba2155);
            for j in 0..F {
                let hash = spread(h[j] ^ seed);
                let idx = (hash >> 40) as usize;
                let tag = (hash as u32) & 0xffff0000;
                let v = self.table[idx];
                let t = if v & 0xffff0000 != tag { tag } else { v };
                self.table[idx] = t;
                indices[j] = idx;
                let z = (t & 255) as usize;
                let o = ((t >> 8) & 255) as usize;
                x[j] = self.log[o] - self.log[z];
                if j <= 9 && (o + z) > 0 {
                    exist = j;
                    nz = (o + z).min(7);
                }
            }
            x[16] = 256;
            x[17] = x[exist].signum() * 256;
            x[18] = if exist >= 4 { x[exist] } else { 0 };
            x[19] = x[0].signum() * 256;
            let ctx = [
                bit,
                16 + pre,
                320 + ((self.cl as usize & 63) * 8 + bit),
                896 + 256 * field + a as usize,
                1500 + exist * 64 + nz * 8 + bit,
                2200 + (field * 11 + pos.min(10)) * 8 + bit,
                2500 + (style & 15) * 64 + (self.cl as usize & 7) * 8 + bit,
            ];
            let mut sum = 0i64;
            for &k in &ctx {
                let w = &self.weights[k];
                for j in 0..W {
                    sum += i64::from(w[j]) * i64::from(x[j]);
                }
            }
            let p = self.sig[((sum >> 16) + 3072).clamp(0, 6144) as usize] as u32;
            let o = c.bit((value as usize >> bit) & 1, p);
            for &idx in &indices {
                let v = self.table[idx];
                let mut a = v & 255;
                let mut b = (v >> 8) & 255;
                if o == 0 {
                    a += 1;
                    if b > 13 {
                        b -= b >> 4;
                    }
                } else {
                    b += 1;
                    if a > 13 {
                        a -= a >> 4;
                    }
                }
                if a >= 255 || b >= 255 {
                    a = (a + 1) >> 1;
                    b = (b + 1) >> 1;
                }
                self.table[idx] = (v & 0xffff0000) | a | (b << 8);
            }
            let err = (o as i32 * 65536) - (p as i32);
            for (q, &k) in ctx.iter().enumerate() {
                let w = &mut self.weights[k];
                let rate = if q == 0 { 22 } else { 20 };
                for j in 0..W {
                    w[j] =
                        (w[j] + ((err * x[j] + (1 << (rate - 1))) >> rate)).clamp(-150000, 150000);
                }
            }
            pre = pre * 2 + o;
        }
        let y = pre as u8;
        self.hist.copy_within(0..31, 1);
        self.hist[0] = y;
        self.cl = (self.cl << 3) | cat(y);
        y
    }
}
impl Data {
    fn store_names(&mut self, c: &mut Coder) -> Res<()> {
        let n = self.names.len();
        // Encode strings in order of repository ID to group related names.
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by_key(|&i| self.rids[i]);
        let mut model = CharModel::new();
        // Byte 1 expands to the owner, byte 2 to its lowercase form.
        // Names containing control bytes use the lossless fallback.
        let mut parts = [vec![String::new(); n], vec![String::new(); n]];
        if c.enc {
            for i in 0..n {
                let (a, b) = self.names[i].split_once('/').ok_or_else(bad)?;
                parts[0][i] = a.to_string();
                parts[1][i] = if a == b {
                    "\x01".to_string()
                } else if a.len() >= 3 {
                    b.replace(a, "\x01")
                        .replace(&a.to_ascii_lowercase(), "\x02")
                } else {
                    b.to_string()
                };
            }
        }
        for field in 0..2 {
            let mut dictionary = HashMap::<String, usize>::new();
            let mut ft = Fenwick::new(n);
            let mut seen = 0;
            let mut prev = 0;
            for (j, &id) in order.iter().enumerate() {
                let word = &parts[field][id];
                if field == 1 && c.adapt((word == "\x01") as usize, 0x3500_0000 + prev) == 1 {
                    parts[1][id] = "\x01".to_string();
                    prev = 8 + (prev & 3);
                    continue;
                }
                let last = dictionary.get(word).copied();
                let dup = c.adapt(last.is_some() as usize, 0x36000000 + field * 16 + prev);
                let style = if field == 0 {
                    0
                } else {
                    let owner = parts[0][id].as_bytes();
                    (owner.iter().any(u8::is_ascii_digit) as usize)
                        | ((owner.iter().any(u8::is_ascii_uppercase) as usize) << 1)
                        | ((owner.len() > 12) as usize) << 2
                };
                if dup == 0 {
                    let mut buf = vec![];
                    let mut pos = 0;
                    loop {
                        let ch = model.byte(
                            c,
                            word.as_bytes().get(pos).copied().unwrap_or(0),
                            field,
                            pos,
                            style,
                        );
                        if ch == 0 {
                            break;
                        }
                        buf.push(ch);
                        pos += 1;
                        if pos > 5000 {
                            return Err(bad());
                        }
                    }
                    if !c.enc {
                        parts[field][id] = String::from_utf8(buf)?;
                    }
                    seen += 1;
                } else {
                    let v = if c.enc {
                        seen - ft.sum(last.ok_or_else(bad)? + 1)
                    } else {
                        0
                    };
                    let rank = c.num(700 + field, v as u64) as usize;
                    if rank >= seen {
                        return Err(bad());
                    }
                    let idx = ft.select(seen - rank - 1);
                    if !c.enc {
                        parts[field][id] = parts[field][order[idx]].clone();
                    }
                    ft.add(idx, -1);
                }
                ft.add(j, 1);
                if c.enc {
                    dictionary.insert(parts[field][id].clone(), j);
                }
                prev = (prev * 2 + dup) & 7;
            }
        }
        if !c.enc {
            for i in 0..n {
                let x = &parts[0][i];
                let y = parts[1][i]
                    .replace('\x01', x)
                    .replace('\x02', &x.to_ascii_lowercase());
                self.names[i] = format!("{x}/{y}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record(id: &str, kind: &str, rid: u64, name: &str, time: i64) -> Row {
        (
            EventKey {
                id: id.into(),
                event_type: kind.into(),
            },
            EventValue {
                repo: Repo {
                    id: rid,
                    name: name.into(),
                    url: format!("https://api.github.com/repos/{name}"),
                },
                created_at: hour(time),
            },
        )
    }
    fn roundtrip(mut rows: Vec<Row>, expected_tag: u8) {
        let codec = WangCodec::new();
        let a = codec.encode(&rows).unwrap();
        assert_eq!(a[0], expected_tag);
        assert_eq!(a, codec.encode(&rows).unwrap());
        let b = codec.decode(&a).unwrap();
        rows.sort_by(|x, y| x.0.cmp(&y.0));
        assert_eq!(rows, b);
    }
    #[test]
    fn reference_chains_renames_and_repeated_keys() {
        let x = record("91", "push", 312, "World/world-map", 57);
        roundtrip(
            vec![
                x.clone(),
                record("1", "fork", 3, "Ana/Ana", 15),
                record("10", "push", 5, "小组/项目", 12),
                record("5", "star", 312, "World/world-map", 15),
                record("5", "star", 312, "World/world-map", 16),
                record("8", "push", 312, "World/World-v2", 17),
                x,
            ],
            1,
        );
    }
    #[test]
    fn arbitrary_input_fallback() {
        let mut x = record("001", "push", 2, "a/b", 123);
        x.1.repo.url = "https://example.org/a/b".to_string();
        roundtrip(vec![x], 0);
    }
    #[test]
    fn empty_and_sorted_with_variable_width_ids() {
        roundtrip(vec![], 1);
        let mut rows = Vec::new();
        for i in 0..1300 {
            let k = (i * 577 + 12) % 43;
            let name = format!("O{}/r-{}", k % 13, k % 19);
            rows.push(record(
                &i.to_string(),
                if i % 3 == 0 { "create" } else { "push" },
                k,
                &name,
                31 + (i / 3) as i64,
            ));
        }
        rows.reverse();
        roundtrip(rows, 1);
    }
}
